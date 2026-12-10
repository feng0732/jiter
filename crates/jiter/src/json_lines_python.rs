//! Python binding for streaming JSON Lines parsing.
//!
//! [`JsonLinesReader`] consumes arbitrary byte chunks and yields one Python value per line, with
//! each value's 1-based line number in the whole input available alongside it. Lines are split
//! outside of Python and only the line currently being parsed is held, so a five megabyte line
//! and a stream of short ones both stay bounded.

use std::borrow::Cow;

use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::PartialMode;
use crate::errors::JsonError;
use crate::json_lines::{is_blank, trim_line_end};
use crate::py_lossless_float::FloatMode;
use crate::py_string_cache::StringCacheMode;
use crate::python::PythonParse;

/// When a consumed prefix is at least this large and at least half the buffer, it is dropped.
const COMPACT_MIN_BYTES: usize = 32 * 1024;

/// Buffers whose capacity grew past this are released instead of kept for the next line.
const SHRINK_CAPACITY_BYTES: usize = 1024 * 1024;

/// Grow `buffer` so `extra` more bytes fit, growing by 1.25x when that is enough.
///
/// `Vec` growth doubles, which would ask for an allocation of twice the length when a line
/// crosses a power of two; for a five megabyte line that transient allocation alone would break
/// an eight MiB budget. A 1.25x factor keeps the final capacity within a quarter of the bytes
/// held while total copying stays geometric.
#[inline]
fn reserve_for(buffer: &mut Vec<u8>, extra: usize) {
    let needed = buffer.len().saturating_add(extra);
    if buffer.capacity() >= needed {
        return;
    }
    let target = (buffer.capacity().saturating_mul(5) / 4).max(needed);
    buffer.reserve_exact(target - buffer.len());
}

/// Accumulates chunks and yields parsed JSON Lines values one at a time.
///
/// Feed bytes with `feed` and take values with `next_value` until it returns `None`, then call
/// `finish` once the input ends to flush an unterminated final line. Each value is returned as a
/// `(line_number, value)` pair, where the number is the value's 1-based line in the whole input.
///
/// Only the bytes of the line being parsed are held; bytes of finished lines are released before
/// the next value is handed out.
#[pyclass(module = "jiter")]
#[allow(clippy::struct_excessive_bools)] // the parse options are naturally a set of flags
pub struct JsonLinesReader {
    /// Received bytes not yet discarded; `start` is the first byte not handed out.
    buffer: Vec<u8>,
    start: usize,
    /// Offset from which the next newline search resumes.
    scan_from: usize,
    /// 1-based number of the line currently being assembled.
    line_number: usize,
    /// Whether blank lines are skipped (still counted).
    skip_empty_lines: bool,
    /// Whether the final unterminated line has been handed out.
    finished: bool,
    /// Parse options.
    allow_inf_nan: bool,
    cache_mode: StringCacheMode,
    partial_mode: PartialMode,
    catch_duplicate_keys: bool,
    float_mode: FloatMode,
}

#[allow(clippy::fn_params_excessive_bools)]
#[pymethods]
impl JsonLinesReader {
    #[new]
    #[pyo3(signature = (
        *,
        allow_inf_nan=true,
        cache_mode=StringCacheMode::All,
        partial_mode=PartialMode::Off,
        catch_duplicate_keys=false,
        float_mode=FloatMode::Float,
        skip_empty_lines=true,
    ))]
    fn new(
        allow_inf_nan: bool,
        cache_mode: StringCacheMode,
        partial_mode: PartialMode,
        catch_duplicate_keys: bool,
        float_mode: FloatMode,
        skip_empty_lines: bool,
    ) -> Self {
        Self {
            buffer: Vec::new(),
            start: 0,
            scan_from: 0,
            line_number: 1,
            skip_empty_lines,
            finished: false,
            allow_inf_nan,
            cache_mode,
            partial_mode,
            catch_duplicate_keys,
            float_mode,
        }
    }

    /// Append a chunk of bytes to be parsed.
    ///
    /// `bytes` and `bytearray` are accepted; `bytes` is read without a copy before the chunk is
    /// copied into the reader, so either may be released afterwards.
    #[allow(clippy::needless_pass_by_value)] // pyo3 extracts the bytes argument by value
    fn feed(&mut self, data: Cow<'_, [u8]>) {
        if data.is_empty() {
            return;
        }
        reserve_for(&mut self.buffer, data.len());
        self.buffer.extend_from_slice(&data);
    }

    /// Parse and return the next value as `(line_number, value)`, or `None` when no complete
    /// lines are buffered.
    ///
    /// A line that is not valid JSON raises `ValueError` with the value's line number in the
    /// whole input.
    fn next_value<'py>(&mut self, py: Python<'py>) -> PyResult<Option<(usize, Bound<'py, PyAny>)>> {
        loop {
            self.compact_consumed();
            if self.start >= self.buffer.len() {
                return Ok(None);
            }
            let Some(relative) = memchr::memchr(b'\n', &self.buffer[self.scan_from..]) else {
                self.scan_from = self.buffer.len();
                return Ok(None);
            };
            let end = self.scan_from + relative;
            let line = trim_line_end(&self.buffer[self.start..end]);
            let number = self.line_number;
            self.line_number += 1;
            self.start = end + 1;
            self.scan_from = self.start;
            if self.skip_empty_lines && is_blank(line) {
                continue;
            }
            let value = self.parse_line(py, line, number)?;
            return Ok(Some((number, value)));
        }
    }

    /// After the input has ended, parse and return a final unterminated line as
    /// `(line_number, value)`, or `None` if it ended with a newline or was blank.
    ///
    /// Calling this more than once returns `None` after the first call.
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Option<(usize, Bound<'py, PyAny>)>> {
        if self.finished {
            return Ok(None);
        }
        self.compact_consumed();
        self.finished = true;
        if self.start >= self.buffer.len() {
            return Ok(None);
        }
        let line = trim_line_end(&self.buffer[self.start..]);
        let number = self.line_number;
        self.line_number += 1;
        self.start = self.buffer.len();
        if self.skip_empty_lines && is_blank(line) {
            return Ok(None);
        }
        let value = self.parse_line(py, line, number)?;
        Ok(Some((number, value)))
    }

    /// Parse an iterable of byte chunks, returning an iterator of `(line_number, value)`.
    ///
    /// Chunks may be of any size, including empty and larger than any line. When the iterable is
    /// exhausted an unterminated final line is flushed too. The returned iterator holds the
    /// reader, so do not feed it separately while iterating.
    #[pyo3(signature = (chunks, /))]
    #[allow(clippy::needless_pass_by_value)] // pyo3 extracts the receiver and argument by value
    fn iter_chunks<'py>(slf: Bound<'py, Self>, chunks: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyIterator>> {
        let py = slf.py();
        let chunks = PyIterator::from_object(&chunks)?;
        let iterator = Py::new(
            py,
            JsonLinesChunkIterator {
                reader: slf.unbind(),
                chunks: chunks.unbind(),
            },
        )?;
        PyIterator::from_object(iterator.into_bound(py).as_any())
    }

    /// 1-based number of the line currently being assembled.
    #[getter]
    fn line_number(&self) -> usize {
        self.line_number
    }

    /// Number of bytes buffered but not yet handed out.
    #[getter]
    fn buffered_len(&self) -> usize {
        self.buffer.len() - self.start
    }

    /// Clear all state so the reader can parse a new stream, keeping its options.
    fn reset(&mut self) {
        self.buffer = Vec::new();
        self.start = 0;
        self.scan_from = 0;
        self.line_number = 1;
        self.finished = false;
    }
}

impl JsonLinesReader {
    fn parse_line<'py>(&self, py: Python<'py>, line: &[u8], line_number: usize) -> PyResult<Bound<'py, PyAny>> {
        let parse_builder = PythonParse {
            allow_inf_nan: self.allow_inf_nan,
            cache_mode: self.cache_mode,
            partial_mode: self.partial_mode,
            catch_duplicate_keys: self.catch_duplicate_keys,
            float_mode: self.float_mode,
        };
        parse_builder
            .python_parse(py, line)
            .map_err(|e| map_line_error(&e, line, line_number))
    }

    /// Parse the next value if one is buffered, or finish the stream once its iterator is done.
    fn next_from_chunks<'py>(
        &mut self,
        py: Python<'py>,
        chunks: &mut Bound<'py, PyIterator>,
    ) -> PyResult<Option<(usize, Bound<'py, PyAny>)>> {
        loop {
            if let Some(value) = self.next_value(py)? {
                return Ok(Some(value));
            }
            if self.finished {
                return Ok(None);
            }
            match chunks.next() {
                Some(Ok(chunk)) => {
                    let bytes = chunk.extract::<Cow<'_, [u8]>>()?;
                    self.feed(bytes);
                }
                Some(Err(e)) => return Err(e),
                None => return self.finish(py),
            }
        }
    }

    fn compact_consumed(&mut self) {
        if self.start == 0 {
            return;
        }
        if self.start >= self.buffer.len() {
            self.buffer.clear();
            self.start = 0;
            self.scan_from = 0;
            if self.buffer.capacity() > SHRINK_CAPACITY_BYTES {
                self.buffer = Vec::new();
            }
        } else if self.start >= COMPACT_MIN_BYTES && self.start * 2 >= self.buffer.len() {
            self.buffer.drain(..self.start);
            self.scan_from -= self.start;
            self.start = 0;
        }
    }
}

/// Iterates the `(line_number, value)` pairs of a reader fed from an iterator of chunks.
#[pyclass(module = "jiter")]
struct JsonLinesChunkIterator {
    reader: Py<JsonLinesReader>,
    chunks: Py<PyIterator>,
}

#[pymethods]
impl JsonLinesChunkIterator {
    fn __iter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<(usize, Bound<'py, PyAny>)>> {
        let mut reader = self.reader.borrow_mut(py);
        let mut chunks = self.chunks.bind(py).clone();
        reader.next_from_chunks(py, &mut chunks)
    }
}

/// Map a per-line parse error to a `ValueError` whose line number is the value's line.
fn map_line_error(e: &JsonError, line: &[u8], line_number: usize) -> PyErr {
    // Errors from a line index into it; the column is that position within the line.
    let column = e.index.min(line.len()) + 1;
    let message = format!("{} at line {} column {}", e.error_type, line_number, column);
    pyo3::exceptions::PyValueError::new_err(message)
}

/// Parse an iterable of byte chunks as JSON Lines, returning an iterator of `(line_number, value)`.
///
/// Chunks may be of any size. This is a shorthand for constructing a [`JsonLinesReader`] and calling
/// `iter_chunks` on it.
#[pyfunction]
#[pyo3(signature = (
    chunks,
    /,
    *,
    allow_inf_nan=true,
    cache_mode=StringCacheMode::All,
    partial_mode=PartialMode::Off,
    catch_duplicate_keys=false,
    float_mode=FloatMode::Float,
    skip_empty_lines=true,
))]
#[allow(clippy::fn_params_excessive_bools)]
#[allow(clippy::too_many_arguments)] // the options mirror `JsonLinesReader::new`, which pyo3 spreads
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts the arguments by value
pub fn iter_json_lines<'py>(
    py: Python<'py>,
    chunks: Bound<'py, PyAny>,
    allow_inf_nan: bool,
    cache_mode: StringCacheMode,
    partial_mode: PartialMode,
    catch_duplicate_keys: bool,
    float_mode: FloatMode,
    skip_empty_lines: bool,
) -> PyResult<Bound<'py, PyIterator>> {
    let reader = Py::new(
        py,
        JsonLinesReader {
            buffer: Vec::new(),
            start: 0,
            scan_from: 0,
            line_number: 1,
            skip_empty_lines,
            finished: false,
            allow_inf_nan,
            cache_mode,
            partial_mode,
            catch_duplicate_keys,
            float_mode,
        },
    )?;
    let reader = reader.into_bound(py);
    let chunks = PyIterator::from_object(&chunks)?;
    let iterator = Py::new(
        py,
        JsonLinesChunkIterator {
            reader: reader.clone().unbind(),
            chunks: chunks.unbind(),
        },
    )?;
    PyIterator::from_object(iterator.into_bound(py).as_any())
}
