"""Tests for the streaming JSON Lines reader."""

import json

import jiter
import pytest
from dirty_equals import IsFloatNan


def read_chunks(data: bytes, chunk_size: int) -> list[tuple[int, object]]:
    """Drive a reader over a stream of fixed-size chunks and finish it."""
    reader = jiter.JsonLinesReader()
    out = []
    for offset in range(0, len(data), chunk_size):
        reader.feed(data[offset : offset + chunk_size])
        while True:
            value = reader.next_value()
            if value is None:
                break
            out.append(value)
    value = reader.finish()
    if value is not None:
        out.append(value)
    return out


def test_basic_reader():
    reader = jiter.JsonLinesReader()
    reader.feed(b'{"a": 1}\n{"b"')
    assert reader.next_value() == (1, {'a': 1})
    assert reader.next_value() is None
    reader.feed(b': 2}\n')
    assert reader.next_value() == (2, {'b': 2})
    assert reader.next_value() is None
    assert reader.finish() is None


def test_no_trailing_newline():
    reader = jiter.JsonLinesReader()
    reader.feed(b'{"a": 1}\n{"b": 2}')
    assert reader.next_value() == (1, {'a': 1})
    assert reader.next_value() is None
    assert reader.finish() == (2, {'b': 2})
    assert reader.finish() is None


def test_line_numbers_count_globally():
    data = b'\n\n{"a": 1}\n\n{"b": 2}\n   \n{"c": 3}'
    for chunk_size in range(1, len(data) + 1):
        assert read_chunks(data, chunk_size) == [
            (3, {'a': 1}),
            (5, {'b': 2}),
            (7, {'c': 3}),
        ]


def test_crlf():
    data = b'{"a": 1}\r\n{"b": 2}\r\n[1, 2]\r\n'
    assert read_chunks(data, 1) == [(1, {'a': 1}), (2, {'b': 2}), (3, [1, 2])]


def test_skip_empty_lines_off_raises_on_blank():
    reader = jiter.JsonLinesReader(skip_empty_lines=False)
    reader.feed(b'{"a": 1}\n\n{"b": 2}\n')
    assert reader.next_value() == (1, {'a': 1})
    # the blank line is handed out with its real line number and rejected as JSON
    with pytest.raises(ValueError, match='at line 2 column 1'):
        reader.next_value()
    assert reader.next_value() == (3, {'b': 2})


def test_error_reports_global_line_number():
    reader = jiter.JsonLinesReader()
    reader.feed(b'{"a": 1}\n[1, 2,]\n')
    assert reader.next_value() == (1, {'a': 1})
    with pytest.raises(ValueError, match='trailing comma at line 2 column 7'):
        reader.next_value()


def test_accepts_bytes_and_bytearray():
    reader = jiter.JsonLinesReader()
    reader.feed(bytearray(b'{"a": 1}\n'))
    reader.feed(b'{"b": 2}\n')
    assert reader.next_value() == (1, {'a': 1})
    assert reader.next_value() == (2, {'b': 2})


def test_iter_chunks():
    chunks = [b'{"a": 1}\n{"b"', b': 2}\r\n', b'[1, 2]', b'\n[3]']
    reader = jiter.JsonLinesReader()
    assert list(reader.iter_chunks(iter(chunks))) == [
        (1, {'a': 1}),
        (2, {'b': 2}),
        (3, [1, 2]),
        (4, [3]),
    ]


def test_iter_json_lines_shorthand():
    chunks = [b'{"a": 1}\n{"b"', b': 2}\r\n', b'[1, 2]', b'\n[3]']
    assert list(jiter.iter_json_lines(iter(chunks))) == [
        (1, {'a': 1}),
        (2, {'b': 2}),
        (3, [1, 2]),
        (4, [3]),
    ]


def test_iter_json_lines_options():
    with pytest.raises(ValueError, match='expected value at line 1 column 2'):
        list(jiter.iter_json_lines(iter([b'[NaN]\n']), allow_inf_nan=False))
    assert list(jiter.iter_json_lines(iter([b'[NaN]\n']), allow_inf_nan=True)) == [
        (1, [IsFloatNan()])
    ]


def test_iter_chunks_random_sizes():
    data = b'{"a": 1}\n{"b": 2}\n[1, 2]\n"str"\n42\ntrue\nnull'
    expected = [json.loads(line) for line in data.split(b'\n')]
    for chunk_size in range(1, len(data) + 1):
        chunks = [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]
        reader = jiter.JsonLinesReader()
        values = [value for _, value in reader.iter_chunks(iter(chunks))]
        assert values == expected


def test_options_are_forwarded():
    reader = jiter.JsonLinesReader(cache_mode=False, allow_inf_nan=False)
    reader.feed(b'[NaN]\n')
    with pytest.raises(ValueError, match='expected value at line 1 column 2'):
        reader.next_value()


def test_lossless_float_mode():
    reader = jiter.JsonLinesReader(float_mode='lossless-float')
    reader.feed(b'[1.0]\n')
    ((_, value),) = [reader.next_value()]
    assert bytes(value[0]) == b'1.0'


def test_reset():
    reader = jiter.JsonLinesReader()
    reader.feed(b'{"a": 1}\n{"b": 2}\n')
    while reader.next_value() is not None:
        pass
    assert reader.line_number == 3
    reader.reset()
    assert reader.line_number == 1
    reader.feed(b'{"c": 3}\n')
    assert reader.next_value() == (1, {'c': 3})


def test_five_megabyte_line_matches_one_shot():
    # count + a leading `[` and trailing `]`; 7 bytes per element (`123456,` minus the last comma)
    count = 5 * 1024 * 1024 // 7 + 2
    big_line = b'[' + b','.join(b'123456' for _ in range(count)) + b']'
    assert len(big_line) >= 5 * 1024 * 1024
    data = big_line + b'\n{"after": true}\n'
    expected_line = json.loads(big_line)
    assert expected_line == jiter.from_json(big_line)

    for chunk_size in (64 * 1024, 128 * 1024, 1024 * 1024, len(big_line)):
        values = read_chunks(data, chunk_size)
        assert values == [(1, expected_line), (2, {'after': True})]


def test_sixty_four_kib_chunks_do_not_accumulate_input():
    """The reader holds only the line being assembled, never the whole stream.

    Ordinary lines are dropped as values are taken, so buffered bytes stay small while a
    five-megabyte line is buffered only until it is complete. The buffer's own peak is
    covered by the Rust allocation test; here we check it never retains the stream.
    """
    short_line = b'{"k": "v"}\n'
    data = short_line * 200_000
    reader = jiter.JsonLinesReader()
    chunk_size = 64 * 1024
    max_buffered = 0
    count = 0
    for offset in range(0, len(data), chunk_size):
        reader.feed(data[offset : offset + chunk_size])
        while reader.next_value() is not None:
            count += 1
            max_buffered = max(max_buffered, reader.buffered_len)
    assert count == 200_000
    # At most one chunk plus at most one line is ever held.
    assert max_buffered <= chunk_size + len(short_line)

    # A five megabyte line is likewise a single buffered line, not the stream around it.
    big_line = (
        b'[' + b','.join(b'123456' for _ in range(5 * 1024 * 1024 // 7 + 2)) + b']'
    )
    data = big_line + b'\n{"after": true}\n'
    reader = jiter.JsonLinesReader()
    max_buffered = 0
    for offset in range(0, len(data), chunk_size):
        reader.feed(data[offset : offset + chunk_size])
        while reader.next_value() is not None:
            max_buffered = max(max_buffered, reader.buffered_len)
    assert max_buffered <= len(big_line) + chunk_size
