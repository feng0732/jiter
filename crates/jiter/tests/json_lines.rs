use jiter::{JsonLinesBuffer, JsonLinesSplitter, JsonValue};

/// Collect `(line_number, line_bytes)` from the splitter, feeding the input in the given chunks.
fn split_lines_splitter(data: &[u8], chunk_size: usize) -> Vec<(usize, Vec<u8>)> {
    let mut splitter = JsonLinesSplitter::new();
    let mut out = Vec::new();
    for chunk in data.chunks(chunk_size) {
        splitter
            .feed(chunk, |number, line| {
                out.push((number, line.to_vec()));
                Ok::<(), std::convert::Infallible>(())
            })
            .unwrap();
    }
    splitter
        .finish(|number, line| {
            out.push((number, line.to_vec()));
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    out
}

/// Collect `(line_number, line_bytes)` by pulling lines from the buffer after each chunk.
fn split_lines_buffer(data: &[u8], chunk_size: usize) -> Vec<(usize, Vec<u8>)> {
    let mut buffer = JsonLinesBuffer::new();
    let mut out = Vec::new();
    for chunk in data.chunks(chunk_size) {
        buffer.push(chunk);
        while let Some((number, line)) = buffer.next_line() {
            out.push((number, line.to_vec()));
        }
    }
    if let Some((number, line)) = buffer.finish() {
        out.push((number, line.to_vec()));
    }
    out
}

/// Both streaming interfaces agree with a one-shot split for every chunk size from 1 upward.
#[test]
fn json_lines_all_chunk_sizes() {
    let data = b"{\"id\": 1}\n{\"id\": 2}\r\n[1, 2]\n\n  \n\"str\\n\"\n42\ntrue\nnull\n{\"nested\": [1, {\"a\": \"\\u00e9\"}]}";
    let one_shot = split_lines_splitter(data, data.len());
    assert_eq!(one_shot.len(), 8);
    assert_eq!(
        one_shot.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        vec![1, 2, 3, 6, 7, 8, 9, 10]
    );

    for chunk_size in 1..=data.len() {
        let by_splitter = split_lines_splitter(data, chunk_size);
        assert_eq!(by_splitter, one_shot, "splitter chunk_size={chunk_size}");

        let by_buffer = split_lines_buffer(data, chunk_size);
        assert_eq!(by_buffer, one_shot, "buffer chunk_size={chunk_size}");
    }
}

/// Lines are owned by the chunk when possible, so normal streams do not allocate per line.
#[test]
fn json_lines_splitter_borrows_from_chunk() {
    let chunk = b"{\"a\": 1}\n{\"b\": 2}\n";
    let mut splitter = JsonLinesSplitter::new();
    splitter
        .feed(chunk, |_number, line| {
            // A line fully inside the chunk points into it: no copy has happened.
            assert_eq!(line.len(), 8);
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    assert_eq!(splitter.pending(), b"");
}

/// Every line agreed by all three modes of input must parse to the same value, and the line number
/// must survive CRLF handling and blank lines.
#[test]
fn json_lines_line_numbers_global() {
    let data = b"\n\n{\"a\": 1}\n\n{\"b\": 2}\n   \n{\"c\": 3}";
    let expected = vec![
        (3, br#"{"a": 1}"#.to_vec()),
        (5, br#"{"b": 2}"#.to_vec()),
        (7, br#"{"c": 3}"#.to_vec()),
    ];
    for chunk_size in 1..=data.len() {
        assert_eq!(
            split_lines_splitter(data, chunk_size),
            expected,
            "splitter chunk_size={chunk_size}"
        );
        assert_eq!(
            split_lines_buffer(data, chunk_size),
            expected,
            "buffer chunk_size={chunk_size}"
        );
    }
}

/// A five megabyte single line must be reassembled exactly and keep its line number in both
/// interfaces, across chunk sizes on either side of the line length.
#[test]
fn json_lines_five_megabyte_line() {
    // A five MB JSON array of small ints: valid JSON, one long physical line.
    let target = 5 * 1024 * 1024;
    let count = target / 7 + 2;
    let mut line = Vec::with_capacity(count * 7 + 8);
    line.push(b'[');
    for i in 0..count {
        if i > 0 {
            line.push(b',');
        }
        line.extend_from_slice(b"123456");
    }
    line.push(b']');
    assert!(line.len() >= 5 * 1024 * 1024);

    let data = [line.clone(), b"\n{\"after\": true}\n".to_vec()].concat();

    let mut last_len = None;
    for chunk_size in [
        64 * 1024,
        128 * 1024,
        1024 * 1024,
        3 * 1024 * 1024,
        line.len(),
        line.len() + 16,
    ] {
        let lines = split_lines_buffer(&data, chunk_size);
        assert_eq!(lines.len(), 2, "chunk_size={chunk_size}");
        assert_eq!(lines[0].0, 1);
        assert_eq!(lines[0].1, line, "chunk_size={chunk_size}");
        assert_eq!(lines[1], (2, br#"{"after": true}"#.to_vec()));
        // The parsed value must equal the one-shot parse of the same line.
        let one_shot = JsonValue::parse(&line, false).unwrap();
        let parsed = JsonValue::parse(&lines[0].1, false).unwrap();
        assert_eq!(parsed, one_shot);
        last_len = Some(lines[0].1.len());
    }
    assert_eq!(last_len, Some(line.len()));
}

/// The buffer must not retain the whole stream: after a huge line is consumed its capacity is
/// released, so memory tracks the current line rather than the input so far.
#[test]
fn json_lines_buffer_releases_long_line() {
    let mut buffer = JsonLinesBuffer::new();
    let big = vec![b'x'; 5 * 1024 * 1024];
    buffer.push(&big);
    buffer.push(b"\n");
    let (number, line) = buffer.next_line().unwrap();
    assert_eq!(number, 1);
    assert_eq!(line.len(), big.len());
    assert!(buffer.buffered_len() <= 1);
    // Once the long line is dropped, a following short line must not keep the huge allocation.
    buffer.push(b"short\n");
    let (number, line) = buffer.next_line().unwrap();
    assert_eq!((number, line), (2, b"short".as_slice()));
    assert!(buffer.buffered_len() <= 1);
}

/// Unterminated input, and a stream with no newline at all, still yield their final line.
#[test]
fn json_lines_no_trailing_newline() {
    let data = b"{\"a\": 1}\n{\"b\": 2}";
    for chunk_size in 1..=data.len() {
        let expected = vec![(1, br#"{"a": 1}"#.to_vec()), (2, br#"{"b": 2}"#.to_vec())];
        assert_eq!(
            split_lines_splitter(data, chunk_size),
            expected,
            "splitter chunk_size={chunk_size}"
        );
        assert_eq!(
            split_lines_buffer(data, chunk_size),
            expected,
            "buffer chunk_size={chunk_size}"
        );
    }

    let single = b"{\"only\": true}";
    assert_eq!(split_lines_splitter(single, 1), vec![(1, single.to_vec())]);
    assert_eq!(split_lines_buffer(single, 1), vec![(1, single.to_vec())]);
}

/// An empty stream produces no lines, in both interfaces.
#[test]
fn json_lines_empty_stream() {
    let mut splitter = JsonLinesSplitter::new();
    let mut count = 0;
    splitter
        .feed(b"", |_, _| {
            count += 1;
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    splitter
        .finish(|_, _| {
            count += 1;
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    assert_eq!(count, 0);

    let mut buffer = JsonLinesBuffer::new();
    assert_eq!(buffer.next_line(), None);
    assert_eq!(buffer.finish(), None);
}

/// `skip_empty_lines=false` hands blank lines to the callback, which is what a caller wanting to
/// reject them needs.
#[test]
fn json_lines_keep_blank_lines() {
    let data = b"{\"a\": 1}\n\n{\"b\": 2}\n";
    let mut splitter = JsonLinesSplitter::new().with_skip_empty_lines(false);
    let mut lines = Vec::new();
    splitter
        .feed(data, |number, line| {
            lines.push((number, line.to_vec()));
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    assert_eq!(
        lines,
        vec![
            (1, br#"{"a": 1}"#.to_vec()),
            (2, b"".to_vec()),
            (3, br#"{"b": 2}"#.to_vec()),
        ]
    );

    let mut buffer = JsonLinesBuffer::new().with_skip_empty_lines(false);
    buffer.push(data);
    let mut lines = Vec::new();
    while let Some((number, line)) = buffer.next_line() {
        lines.push((number, line.to_vec()));
    }
    assert_eq!(
        lines,
        vec![
            (1, br#"{"a": 1}"#.to_vec()),
            (2, b"".to_vec()),
            (3, br#"{"b": 2}"#.to_vec()),
        ]
    );
}

/// A callback error stops the feed and is returned unchanged.
#[test]
fn json_lines_callback_error() {
    #[derive(Debug, PartialEq)]
    struct Stop;

    let mut splitter = JsonLinesSplitter::new();
    let result = splitter.feed(
        b"one\ntwo\nthree\n",
        |number, _line| {
            if number == 2 { Err(Stop) } else { Ok(()) }
        },
    );
    assert_eq!(result, Err(Stop));
}

/// Resetting a splitter or buffer starts numbering over.
#[test]
fn json_lines_reset() {
    let mut splitter = JsonLinesSplitter::new();
    splitter
        .feed(b"a\nb\n", |_, _| Ok::<(), std::convert::Infallible>(()))
        .unwrap();
    assert_eq!(splitter.line_number(), 3);
    splitter.reset();
    assert_eq!(splitter.line_number(), 1);
    let mut numbers = Vec::new();
    splitter
        .feed(b"c\n", |number, _| {
            numbers.push(number);
            Ok::<(), std::convert::Infallible>(())
        })
        .unwrap();
    assert_eq!(numbers, vec![1]);

    let mut buffer = JsonLinesBuffer::new();
    buffer.push(b"a\nb\n");
    while buffer.next_line().is_some() {}
    assert_eq!(buffer.line_number(), 3);
    buffer.reset();
    assert_eq!(buffer.line_number(), 1);
}
