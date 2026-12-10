import decimal
from collections.abc import Iterable, Iterator
from typing import Any, Literal

def from_json(
    json_data: bytes,
    /,
    *,
    allow_inf_nan: bool = True,
    cache_mode: Literal[True, False, 'all', 'keys', 'none'] = 'all',
    partial_mode: Literal[True, False, 'off', 'on', 'trailing-strings'] = False,
    catch_duplicate_keys: bool = False,
    float_mode: Literal['float', 'decimal', 'lossless-float'] = 'float',
) -> Any:
    """
    Parse input bytes into a JSON object.

    Arguments:
        json_data: The JSON data to parse
        allow_inf_nan: Whether to allow infinity (`Infinity` an `-Infinity`) and `NaN` values to float fields.
            Defaults to True.
        cache_mode: cache Python strings to improve performance at the cost of some memory usage
            - True / 'all' - cache all strings
            - 'keys' - cache only object keys
            - False / 'none' - cache nothing
        partial_mode: How to handle incomplete strings:
            - False / 'off' - raise an exception if the input is incomplete
            - True / 'on' - allow incomplete JSON but discard the last string if it is incomplete
            - 'trailing-strings' - allow incomplete JSON, and include the last incomplete string in the output
        catch_duplicate_keys: if True, raise an exception if objects contain the same key multiple times
        float_mode: How to return floats: as a `float`, `Decimal` or `LosslessFloat`

    Returns:
        Python object built from the JSON input.
    """

class JsonLinesReader:
    """
    Streaming parser for JSON Lines (newline-delimited JSON).

    Feed arbitrary byte chunks with `feed()`, then take each complete line's value with
    `next_value()`. Call `finish()` once the input ends to flush a final line that has no
    trailing newline. Every value is a `(line_number, value)` pair, where `line_number` is the
    value's 1-based line in the whole input.

    Only the bytes of the line being parsed are held, so memory does not grow with the number
    of chunks or the length of the input; a five megabyte line and a stream of short ones both
    stay bounded.
    """

    def __init__(
        self,
        *,
        allow_inf_nan: bool = True,
        cache_mode: Literal[True, False, 'all', 'keys', 'none'] = 'all',
        partial_mode: Literal[True, False, 'off', 'on', 'trailing-strings'] = False,
        catch_duplicate_keys: bool = False,
        float_mode: Literal['float', 'decimal', 'lossless-float'] = 'float',
        skip_empty_lines: bool = True,
    ) -> None:
        """
        Create a reader.

        Arguments mirror `from_json`'s, plus:

        skip_empty_lines: if True, blank (empty or spaces-and-tabs-only) lines are skipped but
            still counted towards line numbers; if False they are handed to `next_value()` and
            normally raise `ValueError`.
        """

    def feed(self, data: bytes | bytearray, /) -> None:
        """
        Append a chunk of bytes to be parsed. The bytes are copied, so the chunk may be
        released afterwards.
        """

    def next_value(self) -> tuple[int, Any] | None:
        """
        Parse and return the next value as `(line_number, value)`, or `None` when no complete
        lines are buffered yet.

        Raises:
            ValueError: if a line is not valid JSON, with its line number in the whole input.
        """

    def finish(self) -> tuple[int, Any] | None:
        """
        After the input ends, parse and return a final unterminated line as
        `(line_number, value)`, or `None` if the last chunk ended with a newline or was blank.
        """

    def iter_chunks(self, chunks: Iterable[bytes], /) -> Iterator[tuple[int, Any]]:
        """
        Parse an iterable of byte chunks, returning an iterator of `(line_number, value)`.

        Chunks may be of any size; an unterminated final line is flushed when the iterable is
        exhausted. The returned iterator holds this reader, so do not feed it separately while
        iterating.
        """

    @property
    def line_number(self) -> int:
        """1-based number of the line currently being assembled."""

    @property
    def buffered_len(self) -> int:
        """Number of bytes buffered but not yet handed out."""

    def reset(self) -> None:
        """Clear all state so a new stream can be parsed, keeping the options."""

def iter_json_lines(
    chunks: Iterable[bytes],
    /,
    *,
    allow_inf_nan: bool = True,
    cache_mode: Literal[True, False, 'all', 'keys', 'none'] = 'all',
    partial_mode: Literal[True, False, 'off', 'on', 'trailing-strings'] = False,
    catch_duplicate_keys: bool = False,
    float_mode: Literal['float', 'decimal', 'lossless-float'] = 'float',
    skip_empty_lines: bool = True,
) -> Iterator[tuple[int, Any]]:
    """
    Parse an iterable of byte chunks as JSON Lines, returning an iterator of
    `(line_number, value)`.

    A shorthand for constructing a `JsonLinesReader` and calling `iter_chunks` on it; chunks may
    be of any size, and options match `JsonLinesReader`.
    """

def cache_clear() -> None:
    """
    Reset the string cache. A cache in use by a parse on another thread is left as it is.
    """

def cache_usage() -> int:
    """
    get the size of the string cache.

    Returns:
        Size of the string cache in bytes.
    """

class LosslessFloat:
    """
    Represents a float from JSON, by holding the underlying bytes representing a float from JSON.
    """
    def __init__(self, json_float: bytes) -> None:
        """Construct a LosslessFloat object from a JSON bytes slice"""

    def as_decimal(self) -> decimal.Decimal:
        """Construct a Python Decimal from the JSON bytes slice"""

    def __float__(self) -> float:
        """Construct a Python float from the JSON bytes slice"""

    def __bytes__(self) -> bytes:
        """Return the JSON bytes slice as bytes"""
