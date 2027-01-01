// /crates/linux-crypto-trust/src/blake3_pure.rs
#![forbid(unsafe_code)]

use std::io::Read;

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const BLAKE3_MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;
    for r in 0..7 {
        round(&mut state, &block);
        if r < 6 {
            let mut permuted = [0u32; 16];
            for i in 0..16 {
                permuted[i] = block[BLAKE3_MSG_PERM[i]];
            }
            block = permuted;
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[inline]
fn words_from_block(bytes: &[u8]) -> [u32; 16] {
    let mut padded = [0u8; BLOCK_LEN];
    padded[..bytes.len()].copy_from_slice(bytes);
    let mut words = [0u32; 16];
    for (i, chunk) in padded.as_chunks::<4>().0.iter().enumerate() {
        words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    words
}

#[inline]
fn first_8(state: &[u32; 16]) -> [u32; 8] {
    [
        state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
    ]
}

#[derive(Clone, Copy)]
struct OutputNode {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl OutputNode {
    fn chaining_value(&self) -> [u32; 8] {
        first_8(&compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_bytes(&self) -> [u8; 32] {
        let words = compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        );
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&words[i].to_le_bytes());
        }
        out
    }
}

fn chunk_output(chunk_bytes: &[u8], chunk_counter: u64) -> OutputNode {
    let mut cv = BLAKE3_IV;
    if chunk_bytes.is_empty() {
        return OutputNode {
            input_cv: cv,
            block_words: [0u32; 16],
            counter: chunk_counter,
            block_len: 0,
            flags: CHUNK_START | CHUNK_END,
        };
    }
    let num_blocks = chunk_bytes.len().div_ceil(BLOCK_LEN);
    for blk in 0..num_blocks.saturating_sub(1) {
        let slice = &chunk_bytes[blk * BLOCK_LEN..(blk + 1) * BLOCK_LEN];
        let flags = if blk == 0 { CHUNK_START } else { 0 };
        cv = first_8(&compress(
            &cv,
            &words_from_block(slice),
            chunk_counter,
            BLOCK_LEN as u32,
            flags,
        ));
    }
    let last_idx = num_blocks - 1;
    let last_slice = &chunk_bytes[last_idx * BLOCK_LEN..];
    let mut flags = CHUNK_END;
    if last_idx == 0 {
        flags |= CHUNK_START;
    }
    OutputNode {
        input_cv: cv,
        block_words: words_from_block(last_slice),
        counter: chunk_counter,
        block_len: last_slice.len() as u32,
        flags,
    }
}

fn parent_output(left_cv: &[u32; 8], right_cv: &[u32; 8]) -> OutputNode {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(left_cv);
    block_words[8..].copy_from_slice(right_cv);
    OutputNode {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT,
    }
}

/// Streaming BLAKE3 hasher using `< 2 KiB` of state regardless of file size (safe on multi-GB GGUF shards).
#[derive(Clone)]
pub struct Blake3Streamer {
    chunk_buf: [u8; CHUNK_LEN],
    chunk_fill: usize,
    chunk_counter: u64,
    cv_stack: Vec<[u32; 8]>,
}

impl Default for Blake3Streamer {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Streamer {
    pub fn new() -> Self {
        Self {
            chunk_buf: [0u8; CHUNK_LEN],
            chunk_fill: 0,
            chunk_counter: 0,
            cv_stack: Vec::with_capacity(32),
        }
    }

    fn push_completed_chunk(&mut self, cv: [u32; 8], total_chunks: u64) {
        let mut new_cv = cv;
        let mut count = total_chunks;
        while (count & 1) == 0 {
            let left = self.cv_stack.pop().expect("cv_stack non-empty");
            new_cv = parent_output(&left, &new_cv).chaining_value();
            count >>= 1;
        }
        self.cv_stack.push(new_cv);
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_fill == CHUNK_LEN {
                let cv = chunk_output(&self.chunk_buf, self.chunk_counter).chaining_value();
                self.chunk_counter += 1;
                self.push_completed_chunk(cv, self.chunk_counter);
                self.chunk_fill = 0;
            }
            let take = (CHUNK_LEN - self.chunk_fill).min(input.len());
            self.chunk_buf[self.chunk_fill..self.chunk_fill + take]
                .copy_from_slice(&input[..take]);
            self.chunk_fill += take;
            input = &input[take..];
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let mut out = chunk_output(&self.chunk_buf[..self.chunk_fill], self.chunk_counter);
        while let Some(left) = self.cv_stack.pop() {
            let right = out.chaining_value();
            out = parent_output(&left, &right);
        }
        out.root_bytes()
    }

    pub fn finalize_hex(self) -> String {
        bytes_to_hex(&self.finalize())
    }
}

pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    let mut s = Blake3Streamer::new();
    s.update(input);
    s.finalize()
}

pub fn blake3_hash_hex(input: &[u8]) -> String {
    bytes_to_hex(&blake3_hash(input))
}

/// Streams any `Read` handle in `64 KiB` chunks and returns `(byte_len, blake3_hex)`.
pub fn blake3_hash_reader<R: Read>(mut reader: R) -> Result<(u64, String), String> {
    let mut hasher = Blake3Streamer::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("stream read error during BLAKE3 verification: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.saturating_add(n as u64);
    }
    Ok((total, hasher.finalize_hex()))
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

pub fn hex_to_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let clean = hex.trim();
    if clean.len() % 2 != 0 {
        return Err("odd-length hex string".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for i in (0..clean.len()).step_by(2) {
        let b = u8::from_str_radix(&clean[i..i + 2], 16)
            .map_err(|_| format!("invalid hex byte at offset {i}"))?;
        out.push(b);
    }
    Ok(out)
}

/// Constant-time byte slice equality preventing timing side-channel leaks.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
