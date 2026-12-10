//! Deterministic checks of the memory held by the JSON Lines reader while it assembles lines.
//!
//! Timing runs cannot be trusted on a busy machine, but allocator traffic can: the counter below
//! tracks bytes currently allocated, so the peak is what the reader actually holds at any moment,
//! not what it ever asked for.
//!
//! This binary runs its checks in sequence (`harness = false`) because the counters are global to
//! the process; a parallel harness would mix the other tests' allocations into each measurement.

#![allow(clippy::print_stdout)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use jiter::{JsonLinesBuffer, JsonLinesSplitter};

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

fn record_alloc(size: usize) {
    let live = LIVE_BYTES.fetch_add(size, Relaxed).saturating_add(size);
    let peak = PEAK_BYTES.load(Relaxed);
    if live > peak {
        PEAK_BYTES.store(live, Relaxed);
    }
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A realloc replaces the old block with the new one; count the change in live bytes.
        if new_size >= layout.size() {
            record_alloc(new_size - layout.size());
        } else {
            LIVE_BYTES.fetch_sub(layout.size() - new_size, Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Mark the start of a measured section: remember how much is live and reset the peak to it.
fn begin() -> usize {
    let baseline = LIVE_BYTES.load(Relaxed);
    PEAK_BYTES.store(baseline, Relaxed);
    baseline
}

/// Peak live bytes during the section started by `begin`, beyond the baseline.
fn peak_over(baseline: usize) -> usize {
    PEAK_BYTES.load(Relaxed).saturating_sub(baseline)
}

/// A JSON line just over `target` bytes, an array of short integers.
fn long_line(target: usize) -> Vec<u8> {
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
    line
}

/// Feeding the buffer in 64 KiB chunks holds roughly one line, not the stream, so the peak stays
/// far under 8 MiB for a five megabyte line.
fn buffer_peak_memory_under_eight_mib() {
    let line = long_line(5 * 1024 * 1024);
    let mut data = line.clone();
    data.push(b'\n');
    data.extend_from_slice(b"\"x\"\n");

    let chunk = 64 * 1024;
    let mut buffer = JsonLinesBuffer::new();
    let baseline = begin();
    for part in data.chunks(chunk) {
        buffer.push(part);
        while let Some((_, line)) = buffer.next_line() {
            // The borrow is dropped here; the reader's own buffer is what we measure.
            std::hint::black_box(line.len());
        }
    }
    let peak = peak_over(baseline);
    assert!(
        peak <= 8 * 1024 * 1024,
        "buffer peak live allocation was {peak} bytes, expected <= 8 MiB"
    );
    // The line itself is five megabytes, so the buffer cannot be holding much less than it.
    assert!(peak >= line.len(), "peak {peak} below the line length {}", line.len());
    println!("buffer_peak_memory_under_eight_mib: peak {peak} bytes over {baseline}");
}

/// The splitter borrows complete lines from each chunk, so for ordinary short lines it holds
/// little more than the unterminated tail.
fn splitter_allocates_little_for_short_lines() {
    let mut data = Vec::new();
    for i in 0..100_000u32 {
        data.extend_from_slice(format!("{{\"id\": {i}}}\n").as_bytes());
    }
    let chunk = 64 * 1024;
    let mut splitter = JsonLinesSplitter::new();
    let baseline = begin();
    let mut count = 0usize;
    for part in data.chunks(chunk) {
        splitter
            .feed(part, |_, line| {
                count += 1;
                std::hint::black_box(line.len());
                Ok::<(), std::convert::Infallible>(())
            })
            .unwrap();
    }
    splitter.finish(|_, _| Ok::<(), std::convert::Infallible>(())).unwrap();
    assert_eq!(count, 100_000);
    // Lines are borrowed from the chunk, so the splitter never holds the line bytes: the peak
    // stays far below the stream's own size (about 1.4 MB here, well under 4 MiB).
    let peak = peak_over(baseline);
    assert!(
        peak <= 4 * 1024 * 1024,
        "splitter peak live allocation was {peak} bytes"
    );
    println!("splitter_allocates_little_for_short_lines: peak {peak} bytes over {baseline}");
}

/// Each line, however long, is held only while it is assembled: the peak does not creep upward
/// over a long stream of long lines.
fn buffer_peak_does_not_grow_with_stream() {
    let line = long_line(1024 * 1024);
    let mut data = Vec::new();
    for _ in 0..8 {
        data.extend_from_slice(&line);
        data.push(b'\n');
    }
    let mut buffer = JsonLinesBuffer::new();
    let baseline = begin();
    let chunk = 64 * 1024;
    for part in data.chunks(chunk) {
        buffer.push(part);
        while let Some((_, line)) = buffer.next_line() {
            std::hint::black_box(line.len());
        }
    }
    let peak = peak_over(baseline);
    assert!(
        peak <= 8 * 1024 * 1024,
        "peak was {peak} bytes for eight one-megabyte lines"
    );
    println!("buffer_peak_does_not_grow_with_stream: peak {peak} bytes over {baseline}");
}

fn main() {
    buffer_peak_memory_under_eight_mib();
    splitter_allocates_little_for_short_lines();
    buffer_peak_does_not_grow_with_stream();
    println!("all json_lines memory checks passed");
}
