//! Text chunking for keyed upserts, as `chunk.ts` of the TypeScript SDK does it: flat windows of words.

use crate::error::{Error, Result};

pub const DEFAULT_CHUNK_WORDS: usize = 200;
pub const DEFAULT_CHUNK_OVERLAP: usize = 0;
/// Chunk `i` of the document keyed `k` has the key `k#i`.
pub const CHUNK_KEY_SEPARATOR: &str = "#";

/// Words per chunk, and words a chunk shares with the previous one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkOptions {
    pub words: usize,
    pub overlap: usize,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        ChunkOptions {
            words: DEFAULT_CHUNK_WORDS,
            overlap: DEFAULT_CHUNK_OVERLAP,
        }
    }
}

impl ChunkOptions {
    pub fn check(self) -> Result<ChunkOptions> {
        if self.words < 1 {
            return Err(Error::invalid(format!(
                "chunk words must be >= 1, got {}",
                self.words
            )));
        }
        if self.overlap >= self.words {
            return Err(Error::invalid(format!(
                "chunk overlap must be in [0, words), got {} for {} words",
                self.overlap, self.words
            )));
        }
        Ok(self)
    }
}

/// One chunk: its index, its text (from its first word to the end of its last), and its word count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub index: usize,
    pub text: String,
    pub words: usize,
}

/// The white space of JavaScript's `\s` minus U+FEFF: what separates words.
fn is_space(c: char) -> bool {
    let cp = c as u32;
    if cp <= 0x20 {
        return cp == 0x20 || (0x09..=0x0d).contains(&cp);
    }
    if cp < 0x85 {
        return false;
    }
    cp == 0x85
        || cp == 0xa0
        || cp == 0x1680
        || (0x2000..=0x200a).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202f
        || cp == 0x205f
        || cp == 0x3000
}

/// Splits `text` into windows of `words` words, each starting `words - overlap` words after the previous one. A
/// text without words gives one empty chunk.
pub fn chunk_text(text: &str, opts: ChunkOptions) -> Result<Vec<Chunk>> {
    let ChunkOptions { words, overlap } = opts.check()?;
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if is_space(c) {
            if let Some(s) = start.take() {
                spans.push((s, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    let n = spans.len();
    if n == 0 {
        return Ok(vec![Chunk {
            index: 0,
            text: String::new(),
            words: 0,
        }]);
    }
    let stride = words - overlap;
    let mut out = Vec::new();
    let mut first = 0;
    loop {
        let last = (first + words).min(n);
        out.push(Chunk {
            index: out.len(),
            text: text[spans[first].0..spans[last - 1].1].to_string(),
            words: last - first,
        });
        if last >= n {
            return Ok(out);
        }
        first += stride;
    }
}

/// The key of chunk `index` of the document keyed `key`.
pub fn chunk_key(key: &str, index: usize) -> String {
    format!("{key}{CHUNK_KEY_SEPARATOR}{index}")
}

/// The chunk index of `key` when it is a chunk key of `parent` (`parent#<digits>`).
pub fn chunk_index_of(key: &str, parent: &str) -> Option<u64> {
    let tail = key
        .strip_prefix(parent)?
        .strip_prefix(CHUNK_KEY_SEPARATOR)?;
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Number("007") is 7; a long run of digits is still a chunk key.
    Some(tail.parse::<u64>().unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_of_words() {
        let c = chunk_text(
            "  a b\u{3000}c d e ",
            ChunkOptions {
                words: 2,
                overlap: 1,
            },
        )
        .unwrap();
        let t: Vec<&str> = c.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(t, ["a b", "b\u{3000}c", "c d", "d e"]);
        assert_eq!(
            chunk_text(" \n ", ChunkOptions::default()).unwrap()[0].text,
            ""
        );
        assert_eq!(chunk_index_of("doc#007", "doc"), Some(7));
        assert_eq!(chunk_index_of("doc#x", "doc"), None);
        assert_eq!(chunk_index_of("doc#", "doc"), None);
        assert_eq!(chunk_key("doc", 3), "doc#3");
    }
}
