//! Streaming JSON Lines (newline-delimited JSON) support.
//!
//! Two pieces live here:
//!
//! - [`JsonLinesSplitter`] hands every complete line of a stream of byte chunks to a callback,
//!   borrowing the line from the chunk whenever it lies entirely inside it.
//! - [`JsonLinesBuffer`] accumulates chunks and lets the caller pull one complete line at a time,
//!   so a consumer that parses each line never holds more than the line it is parsing.
//!
//! Both separate lines on `\n`, strip an optional `\r` before it (so CRLF input works), count
//! line numbers globally across chunks, and by default skip blank lines while still counting them.
//! Buffers grow geometrically with a factor of 1.5 rather than the usual doubling, so assembling
//! a long line never needs a transient allocation of twice its length.

use memchr::memchr;

/// When a consumed prefix is at least this large and at least half the buffer, it is dropped.
const COMPACT_MIN_BYTES: usize = 32 * 1024;

/// Buffers whose capacity grew past this are released instead of kept for the next line.
const SHRINK_CAPACITY_BYTES: usize = 1024 * 1024;

/// Grow `buffer` so `extra` more bytes fit, growing by 1.25x when that is enough.
///
/// The usual `Vec` growth doubles, which would ask for an allocation of twice the length when a
/// line crosses a power of two; for a five megabyte line that transient allocation alone would
/// break an eight MiB budget. A 1.25x factor keeps the final capacity within a quarter of the bytes
/// held while total copying stays geometric, so it remains linear in the input size.
#[inline]
fn reserve_for(buffer: &mut Vec<u8>, extra: usize) {
    let needed = buffer.len().saturating_add(extra);
    if buffer.capacity() >= needed {
        return;
    }
    let target = buffer.capacity().saturating_mul(5) / 4;
    let target = target.max(needed);
    buffer.reserve_exact(target - buffer.len());
}

/// Remove an optional `\r` immediately before the line terminator, or from the final line.
#[inline]
pub(crate) fn trim_line_end(line: &[u8]) -> &[u8] {
    match line.last() {
        Some(b'\r') => &line[..line.len() - 1],
        _ => line,
    }
}

/// Whether a line has nothing a JSON parser could read: only spaces or tabs.
#[inline]
pub(crate) fn is_blank(line: &[u8]) -> bool {
    line.iter().all(|b| matches!(b, b' ' | b'\t'))
}

/// Splits byte chunks into complete JSON Lines lines, pushing each to a callback.
///
/// Feed chunks in the order they arrive with [`JsonLinesSplitter::feed`], and call
/// [`JsonLinesSplitter::finish`] once the input ends so an unterminated final line is not lost.
/// The callback receives the line's 1-based number in the whole input and its bytes, with the
/// line terminator (and an optional `\r` before it) removed.
///
/// A line that lies entirely inside the chunk being fed is borrowed from it, so ordinary streams
/// do not copy their lines at all; only an unterminated tail is copied into the splitter.
///
/// ```
/// use jiter::JsonLinesSplitter;
///
/// let mut splitter = JsonLinesSplitter::new();
/// let mut values = Vec::new();
/// splitter
///     .feed(b"{\"a\": 1}\n{\"b\"", |line_number, line| {
///         values.push((line_number, line.to_vec()));
///         Ok::<(), std::convert::Infallible>(())
///     })
///     .unwrap();
/// splitter
///     .feed(b": 2}\n", |line_number, line| {
///         values.push((line_number, line.to_vec()));
///         Ok::<(), std::convert::Infallible>(())
///     })
///     .unwrap();
///
/// assert_eq!(values[0], (1, br#"{"a": 1}"#.to_vec()));
/// assert_eq!(values[1], (2, br#"{"b": 2}"#.to_vec()));
/// ```
#[derive(Debug, Clone)]
pub struct JsonLinesSplitter {
    /// Bytes of the unterminated line carried over from earlier chunks.
    buffer: Vec<u8>,
    /// 1-based number of the line currently being assembled.
    line_number: usize,
    /// Number of physical lines finished so far, whether or not the callback saw them.
    completed_lines: usize,
    /// Whether blank lines are skipped rather than handed to the callback.
    skip_empty_lines: bool,
}

impl Default for JsonLinesSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonLinesSplitter {
    /// Create a splitter that skips blank lines.
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            line_number: 1,
            completed_lines: 0,
            skip_empty_lines: true,
        }
    }

    /// Set whether blank (empty or spaces-and-tabs-only) lines are skipped.
    ///
    /// Skipped lines still count towards line numbers, so a value keeps the number of the line it
    /// came from. When not skipped they are handed to the callback like other lines, and a JSON
    /// parser will normally reject them.
    #[must_use]
    pub fn with_skip_empty_lines(mut self, skip: bool) -> Self {
        self.skip_empty_lines = skip;
        self
    }

    /// 1-based number of the line currently being assembled.
    pub fn line_number(&self) -> usize {
        self.line_number
    }

    /// Number of physical lines finished so far, including skipped ones.
    pub fn completed_lines(&self) -> usize {
        self.completed_lines
    }

    /// Bytes of the unterminated line carried over from earlier chunks.
    pub fn pending(&self) -> &[u8] {
        &self.buffer
    }

    /// Clear all state, as if newly constructed. The configuration is kept.
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.line_number = 1;
        self.completed_lines = 0;
    }

    /// Consume a chunk, calling `f` for each complete line it finishes.
    ///
    /// The line given to `f` excludes the `\n` terminator and an immediately preceding `\r`.
    /// Complete lines inside `chunk` are borrowed from it; only an unterminated tail is copied
    /// into the splitter.
    ///
    /// If `f` returns an error it propagates and the chunk is left partly consumed, so the
    /// splitter should be [`reset`](Self::reset) before further use.
    pub fn feed<F, E>(&mut self, chunk: &[u8], mut f: F) -> Result<(), E>
    where
        F: FnMut(usize, &[u8]) -> Result<(), E>,
    {
        if chunk.is_empty() {
            return Ok(());
        }

        if self.buffer.is_empty() {
            self.feed_unbuffered(chunk, &mut f)
        } else {
            self.feed_buffered(chunk, &mut f)
        }
    }

    /// Finish the stream, calling `f` for a final unterminated line if there is one.
    ///
    /// Afterwards the splitter is empty but keeps its line count, so continuing with another
    /// stream keeps numbering; call [`reset`](Self::reset) to start over.
    pub fn finish<F, E>(&mut self, mut f: F) -> Result<(), E>
    where
        F: FnMut(usize, &[u8]) -> Result<(), E>,
    {
        if self.buffer.is_empty() {
            return Ok(());
        }

        let line_number = self.line_number;
        self.line_number += 1;
        self.completed_lines += 1;
        let blank = self.skip_empty_lines && is_blank(trim_line_end(&self.buffer));
        let result = if blank {
            Ok(())
        } else {
            f(line_number, trim_line_end(&self.buffer))
        };
        self.buffer.clear();
        if self.buffer.capacity() > SHRINK_CAPACITY_BYTES {
            self.buffer = Vec::new();
        }
        result
    }

    fn feed_unbuffered<F, E>(&mut self, chunk: &[u8], f: &mut F) -> Result<(), E>
    where
        F: FnMut(usize, &[u8]) -> Result<(), E>,
    {
        let mut start = 0;
        while let Some(relative) = memchr(b'\n', &chunk[start..]) {
            let end = start + relative;
            let line_number = self.line_number;
            self.line_number += 1;
            self.completed_lines += 1;
            let line = trim_line_end(&chunk[start..end]);
            start = end + 1;
            if !(self.skip_empty_lines && is_blank(line))
                && let Err(e) = f(line_number, line)
            {
                return Err(e);
            }
        }
        if start < chunk.len() {
            reserve_for(&mut self.buffer, chunk.len() - start);
            self.buffer.extend_from_slice(&chunk[start..]);
        }
        Ok(())
    }

    fn feed_buffered<F, E>(&mut self, chunk: &[u8], f: &mut F) -> Result<(), E>
    where
        F: FnMut(usize, &[u8]) -> Result<(), E>,
    {
        // The buffer never contains a `\n` on entry: it only holds an unterminated tail, so
        // searching from its end finds the first line end without rescanning carried bytes.
        let buffered = self.buffer.len();
        reserve_for(&mut self.buffer, chunk.len());
        self.buffer.extend_from_slice(chunk);

        let mut line_start = 0;
        let mut search_from = buffered;
        let mut line_number = self.line_number;
        let mut completed = self.completed_lines;
        let mut result = Ok(());

        while let Some(relative) = memchr(b'\n', &self.buffer[search_from..]) {
            let end = search_from + relative;
            let line = trim_line_end(&self.buffer[line_start..end]);
            let number = line_number;
            line_number += 1;
            completed += 1;
            line_start = end + 1;
            search_from = line_start;
            if !(self.skip_empty_lines && is_blank(line))
                && let Err(e) = f(number, line)
            {
                result = Err(e);
                break;
            }
        }

        // Compact once per chunk rather than once per line, so many short lines do not repeatedly
        // shift the rest of the chunk along.
        self.buffer.drain(..line_start);
        self.line_number = line_number;
        self.completed_lines = completed;
        result
    }
}

/// Accumulates chunks and yields complete lines one at a time.
///
/// Push each chunk with [`JsonLinesBuffer::push`] as it arrives, then take complete lines with
/// [`JsonLinesBuffer::next_line`] until it returns `None`, and call
/// [`JsonLinesBuffer::finish`] once the input ends for a final unterminated line.
///
/// Only the bytes of the line currently being assembled are held: bytes of a finished line are
/// dropped before the next line is handed out, so memory does not grow with the number of chunks
/// or the total input length.
///
/// ```
/// use jiter::JsonLinesBuffer;
///
/// let mut buffer = JsonLinesBuffer::new();
/// buffer.push(b"{\"a\": 1}\n{\"b\": 2");
/// assert_eq!(buffer.next_line(), Some((1, br#"{"a": 1}"#.as_slice())));
/// assert_eq!(buffer.next_line(), None);
/// buffer.push(b"}\n");
/// assert_eq!(buffer.next_line(), Some((2, br#"{"b": 2}"#.as_slice())));
/// assert_eq!(buffer.finish(), None);
/// ```
#[derive(Debug, Clone)]
pub struct JsonLinesBuffer {
    /// Bytes received but not yet discarded; a prefix of them may already be consumed.
    buffer: Vec<u8>,
    /// Offset of the first byte not yet handed out.
    start: usize,
    /// Offset from which the next newline search should resume.
    scan_from: usize,
    /// 1-based number of the line currently being assembled.
    line_number: usize,
    /// Whether blank lines are skipped, still counting them.
    skip_empty_lines: bool,
    /// Whether the unterminated final line has been handed out.
    finished: bool,
}

impl Default for JsonLinesBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonLinesBuffer {
    /// Create a buffer that skips blank lines.
    pub fn new() -> Self {
        Self {
            buffer: Vec::new(),
            start: 0,
            scan_from: 0,
            line_number: 1,
            skip_empty_lines: true,
            finished: false,
        }
    }

    /// Set whether blank (empty or spaces-and-tabs-only) lines are skipped.
    #[must_use]
    pub fn with_skip_empty_lines(mut self, skip: bool) -> Self {
        self.skip_empty_lines = skip;
        self
    }

    /// 1-based number of the line currently being assembled.
    pub fn line_number(&self) -> usize {
        self.line_number
    }

    /// Bytes held but not yet handed out, including a partly consumed prefix.
    pub fn buffered(&self) -> &[u8] {
        &self.buffer[self.start..]
    }

    /// Number of bytes held but not yet handed out.
    pub fn buffered_len(&self) -> usize {
        self.buffer.len() - self.start
    }

    /// Clear all state, as if newly constructed. The configuration is kept.
    pub fn reset(&mut self) {
        self.buffer = Vec::new();
        self.start = 0;
        self.scan_from = 0;
        self.line_number = 1;
        self.finished = false;
    }

    /// Append a chunk. Its bytes are copied into the buffer, which grows geometrically.
    pub fn push(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        reserve_for(&mut self.buffer, chunk.len());
        self.buffer.extend_from_slice(chunk);
    }

    /// Take the next complete line, or `None` if the buffered bytes do not hold one.
    ///
    /// The returned slice borrows this buffer; the caller must drop it before pushing more data
    /// or taking another line.
    pub fn next_line(&mut self) -> Option<(usize, &[u8])> {
        // Compact before taking a slice, so the returned borrow never outlives a call that
        // rewrites the buffer; each field is then written directly below, which the borrow
        // checker can see does not touch the bytes being returned.
        self.compact_consumed();
        loop {
            if self.start >= self.buffer.len() {
                return None;
            }
            let Some(relative) = memchr(b'\n', &self.buffer[self.scan_from..]) else {
                self.scan_from = self.buffer.len();
                return None;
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
            return Some((number, line));
        }
    }

    /// Take the final unterminated line once the input has ended, or `None` if there is none.
    ///
    /// Blank trailing lines are skipped (but counted) like any other blank line.
    pub fn finish(&mut self) -> Option<(usize, &[u8])> {
        if self.finished {
            return None;
        }
        self.compact_consumed();
        self.finished = true;
        if self.start >= self.buffer.len() {
            return None;
        }
        let number = self.line_number;
        self.line_number += 1;
        let line = trim_line_end(&self.buffer[self.start..]);
        self.start = self.buffer.len();
        if self.skip_empty_lines && is_blank(line) {
            return None;
        }
        Some((number, line))
    }

    /// Drop a consumed prefix so memory tracks the line being assembled, not the input.
    fn compact_consumed(&mut self) {
        if self.start == 0 {
            return;
        }
        if self.start >= self.buffer.len() {
            self.buffer.clear();
            self.start = 0;
            self.scan_from = 0;
            // A buffer that grew to hold a long line would otherwise keep that capacity for every
            // short line that follows; release it once the long line is done.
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
