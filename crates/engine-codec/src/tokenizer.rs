use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::sync::LazyLock;

use regex::Regex;

use crate::error::CodecError;
use crate::format::ChatFormat;
use crate::gguf_vocab::{GgufVocab, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL};

const GPT2_REVERSE_LEN: usize = 324;
const UNMAPPED_BYTE: u16 = u16::MAX;
const BYTE_COUNT: usize = 256;
/// Rescanning after every merge is fastest for normal words but quadratic. Longer pieces, such as a
/// minified blob or a DNA sequence, use a heap.
const RESCAN_MAX_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, Default)]
struct PairBuildHasher;

struct PairHasher(u64);

impl Hasher for PairHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for PairBuildHasher {
    type Hasher = PairHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PairHasher(0)
    }
}

type MergeTable = HashMap<(u32, u32), (u32, u32), PairBuildHasher>;
type SpecialIndex = (Vec<(String, u32)>, [bool; BYTE_COUNT]);

#[derive(Debug, Clone)]
pub struct Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    token_bytes: Vec<Vec<u8>>,
    byte_to_token: [u32; BYTE_COUNT],
    merges: MergeTable,
    inkling_pieces: Option<HashMap<Vec<u8>, u32>>,
    format: ChatFormat,
    special_tokens: Vec<(String, u32)>,
    special_first_byte: [bool; BYTE_COUNT],
    eos_token_id: u32,
    padding_token_id: u32,
}

#[derive(Debug, Clone)]
pub struct StreamingDecoder {
    pending: Vec<u8>,
    skip_special: bool,
}

impl Tokenizer {
    pub fn from_gguf_path(path: &Path) -> Result<Self, CodecError> {
        assert!(!path.as_os_str().is_empty());
        let vocab = GgufVocab::load_from_path(path)?;
        let tokenizer = Self::from_vocab(vocab)?;
        assert!(tokenizer.vocab_size() > 0);
        Ok(tokenizer)
    }

    pub fn from_vocab(vocab: GgufVocab) -> Result<Self, CodecError> {
        assert!(!vocab.tokens.is_empty());
        assert_eq!(vocab.tokens.len(), vocab.token_types.len());

        let (b2c, c2b) = build_gpt2_tables();
        let token_to_id = build_token_index(&vocab.tokens)?;
        let byte_to_token = build_byte_to_token(&b2c, &token_to_id)?;
        let token_bytes = build_token_bytes(&vocab.tokens, &vocab.token_types, &c2b)?;
        let merges = build_merge_table(&vocab.merges, &token_to_id)?;
        let (special_tokens, special_first_byte) =
            build_special_index(&vocab.tokens, &vocab.token_types)?;

        let format = ChatFormat::from_architecture(vocab.architecture.as_deref());
        let inkling_pieces = (format == ChatFormat::Inkling).then(|| {
            token_bytes
                .iter()
                .zip(&vocab.token_types)
                .zip(0_u32..)
                .filter(|((_, kind), _)| **kind == TOKEN_TYPE_NORMAL)
                .map(|((bytes, _), id)| (bytes.clone(), id))
                .collect()
        });

        let tok = Self {
            format,
            inkling_pieces,
            tokens: vocab.tokens,
            token_types: vocab.token_types,
            token_bytes,
            byte_to_token,
            merges,
            special_tokens,
            special_first_byte,
            eos_token_id: vocab.eos_token_id,
            padding_token_id: vocab.padding_token_id,
        };
        assert_eq!(tok.tokens.len(), tok.token_bytes.len());
        Ok(tok)
    }

    pub fn format(&self) -> ChatFormat {
        self.format
    }

    pub fn vocab_size(&self) -> u32 {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let size = u32::try_from(self.tokens.len()).unwrap_or(u32::MAX);
        assert!(size > 0);
        size
    }

    pub fn eos_token_id(&self) -> u32 {
        assert!(!self.tokens.is_empty());
        let id = self.eos_token_id;
        assert!(usize::try_from(id).unwrap_or(usize::MAX) < self.tokens.len());
        id
    }

    pub fn padding_token_id(&self) -> u32 {
        assert!(!self.tokens.is_empty());
        let id = self.padding_token_id;
        assert!(usize::try_from(id).unwrap_or(usize::MAX) < self.tokens.len());
        id
    }

    pub fn is_special_token(&self, token_id: u32) -> bool {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let Ok(idx) = usize::try_from(token_id) else {
            return false;
        };
        let is_ctrl = self.token_types.get(idx).copied() == Some(TOKEN_TYPE_CONTROL);
        assert_eq!(self.token_types.len(), self.token_bytes.len());
        is_ctrl
    }

    pub fn is_special_or_pad(&self, token_id: u32) -> bool {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let Ok(idx) = usize::try_from(token_id) else {
            return false;
        };
        let is_non_normal = self.token_types.get(idx).copied() != Some(TOKEN_TYPE_NORMAL);
        assert_eq!(self.token_types.len(), self.token_bytes.len());
        is_non_normal
    }

    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        assert_eq!(self.tokens.len(), self.token_bytes.len());
        let idx = usize::try_from(token_id).ok()?;
        let bytes = self.token_bytes.get(idx).map(Vec::as_slice);
        if bytes.is_some() {
            assert!(idx < self.token_bytes.len());
        }
        bytes
    }

    pub fn special_token_id(&self, token: &str) -> Option<u32> {
        assert!(!token.is_empty());
        for (text, id) in &self.special_tokens {
            if text == token {
                assert!(usize::try_from(*id).unwrap_or(usize::MAX) < self.tokens.len());
                return Some(*id);
            }
        }
        assert!(self.special_tokens.len() <= self.tokens.len());
        None
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<u32> {
        assert!(!self.tokens.is_empty());
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        self.encode_into(text, allow_special, &mut out);
        assert!(out.len() <= text.len());
        out
    }

    pub fn encode_into(&self, text: &str, allow_special: bool, out: &mut Vec<u32>) {
        assert!(!self.tokens.is_empty());
        let before = out.len();
        if text.is_empty() {
            assert_eq!(out.len(), before);
            return;
        }
        if allow_special {
            self.encode_with_specials(text, out);
        } else {
            self.encode_plain(text, out);
        }
        assert!(out.len() > before);
    }

    pub fn decode(&self, token_ids: &[u32]) -> String {
        assert_eq!(self.tokens.len(), self.token_bytes.len());
        let mut raw = Vec::with_capacity(token_ids.len() * 4);
        for &token_id in token_ids {
            if let Ok(idx) = usize::try_from(token_id)
                && let Some(bytes) = self.token_bytes.get(idx)
            {
                raw.extend_from_slice(bytes);
            }
        }
        let text = String::from_utf8_lossy(&raw).into_owned();
        if raw.is_empty() {
            assert!(text.is_empty());
        } else {
            assert!(!text.is_empty());
        }
        text
    }

    pub fn decode_skip_special(&self, token_ids: &[u32]) -> String {
        assert_eq!(self.tokens.len(), self.token_bytes.len());
        let mut raw = Vec::with_capacity(token_ids.len() * 4);
        for &token_id in token_ids {
            if self.is_special_or_pad(token_id) {
                continue;
            }
            if let Ok(idx) = usize::try_from(token_id)
                && let Some(bytes) = self.token_bytes.get(idx)
            {
                raw.extend_from_slice(bytes);
            }
        }
        let text = String::from_utf8_lossy(&raw).into_owned();
        assert_eq!(self.tokens.len(), self.token_types.len());
        text
    }

    fn encode_with_specials(&self, text: &str, out: &mut Vec<u32>) {
        assert!(!text.is_empty());
        let bytes = text.as_bytes();
        let mut plain_start: usize = 0;
        let mut pos: usize = 0;

        while pos < bytes.len() {
            if self.special_first_byte[usize::from(bytes[pos])]
                && let Some((tok_len, tok_id)) = self.match_special_at(&text[pos..])
            {
                if plain_start < pos {
                    self.encode_plain(&text[plain_start..pos], out);
                }
                out.push(tok_id);
                pos += tok_len;
                plain_start = pos;
                continue;
            }
            pos += utf8_char_len(bytes[pos]);
        }

        if plain_start < text.len() {
            self.encode_plain(&text[plain_start..], out);
        }
        assert_eq!(pos, bytes.len());
    }

    fn match_special_at(&self, rest: &str) -> Option<(usize, u32)> {
        assert!(!rest.is_empty());
        for (pattern, id) in &self.special_tokens {
            if rest.starts_with(pattern.as_str()) {
                assert!(!pattern.is_empty());
                return Some((pattern.len(), *id));
            }
        }
        assert!(self.special_tokens.len() <= self.tokens.len());
        None
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        assert!(!text.is_empty());
        let mut pos: usize = 0;
        let mut ids = Vec::new();
        while pos < text.len() {
            let rest = &text[pos..];
            let step = if self.inkling_pieces.is_some() {
                inkling_pretoken_len(rest)
            } else {
                next_pretoken_len(rest)
            };
            assert!(step > 0);
            let piece = &text[pos..pos + step];
            self.encode_piece(piece, &mut ids, out);
            pos += step;
        }
        assert_eq!(pos, text.len());
    }

    fn encode_piece(&self, piece: &str, ids: &mut Vec<u32>, out: &mut Vec<u32>) {
        assert!(!piece.is_empty());
        let bytes = piece.as_bytes();
        if bytes.len() == 1 {
            out.push(self.byte_to_token[usize::from(bytes[0])]);
            assert_eq!(bytes.len(), 1);
            return;
        }

        // Inkling's o200k-style vocabulary takes an exact normal-token match before BPE.
        if let Some(words) = &self.inkling_pieces
            && let Some(&id) = words.get(bytes)
        {
            out.push(id);
            return;
        }

        ids.clear();
        for &b in bytes {
            ids.push(self.byte_to_token[usize::from(b)]);
        }

        if ids.len() > RESCAN_MAX_BYTES {
            self.merge_with_heap(ids);
        }
        while ids.len() >= 2 {
            let Some((best_left, best_right, best_merged)) = self.find_best_merge(ids) else {
                break;
            };
            apply_merge_in_place(ids, best_left, best_right, best_merged);
        }

        assert!(!ids.is_empty());
        out.extend_from_slice(ids);
    }

    /// Applies merges in rank order, leftmost first, in O(n log n).
    fn merge_with_heap(&self, ids: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let len = ids.len();
        let mut prev: Vec<usize> = (0..len).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=len).collect();
        let mut heap = BinaryHeap::with_capacity(len);
        let candidate = |ids: &[u32], left: usize, right: usize| {
            let pair = (ids[left], ids[right]);
            let &(rank, merged) = self.merges.get(&pair)?;
            Some(Reverse((rank, left, right, pair, merged)))
        };
        heap.extend((1..len).filter_map(|right| candidate(ids, right - 1, right)));

        while let Some(Reverse((_, left, right, pair, merged))) = heap.pop() {
            // Skip entries whose tokens were merged into something else in the meantime.
            if next[left] != right || (ids[left], ids[right]) != pair {
                continue;
            }
            ids[left] = merged;
            ids[right] = GONE;
            let after = next[right];
            next[left] = after;
            next[right] = GONE as usize;
            if after < len {
                prev[after] = left;
                heap.extend(candidate(ids, left, after));
            }
            if prev[left] < len {
                heap.extend(candidate(ids, prev[left], left));
            }
        }
        ids.retain(|&id| id != GONE);
    }

    fn find_best_merge(&self, ids: &[u32]) -> Option<(u32, u32, u32)> {
        assert!(ids.len() >= 2);
        let mut best_rank = u32::MAX;
        let mut best: Option<(u32, u32, u32)> = None;

        for pair in ids.windows(2) {
            let left = pair[0];
            let right = pair[1];
            if let Some(&(rank, merged)) = self.merges.get(&(left, right))
                && rank < best_rank
            {
                best_rank = rank;
                best = Some((left, right, merged));
            }
        }
        if best.is_some() {
            assert!(best_rank < u32::MAX);
        }
        best
    }
}

impl StreamingDecoder {
    pub fn new(skip_special: bool) -> Self {
        let dec = Self {
            pending: Vec::with_capacity(16),
            skip_special,
        };
        assert!(dec.pending.is_empty());
        assert_eq!(dec.skip_special, skip_special);
        dec
    }

    pub fn has_pending_bytes(&self) -> bool {
        let has = !self.pending.is_empty();
        assert_eq!(has, !self.pending.is_empty());
        assert!(self.pending.len() < 64);
        has
    }

    pub fn push_token(&mut self, tokenizer: &Tokenizer, token_id: u32) -> String {
        assert!(tokenizer.vocab_size() > 0);
        if self.skip_special && tokenizer.is_special_or_pad(token_id) {
            assert!(self.skip_special);
            return String::new();
        }
        if let Some(bytes) = tokenizer.token_bytes(token_id) {
            self.pending.extend_from_slice(bytes);
        }
        let emitted = drain_valid_utf8(&mut self.pending);
        assert!(self.pending.len() < 4);
        emitted
    }

    pub fn push_tokens(&mut self, tokenizer: &Tokenizer, token_ids: &[u32]) -> String {
        assert!(tokenizer.vocab_size() > 0);
        let mut out = String::new();
        for &id in token_ids {
            out.push_str(&self.push_token(tokenizer, id));
        }
        assert!(self.pending.len() < 4);
        out
    }

    pub fn finish(&mut self) -> String {
        let before = self.pending.len();
        if before == 0 {
            assert!(self.pending.is_empty());
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        assert!(self.pending.is_empty());
        assert!(!flushed.is_empty());
        flushed
    }
}

fn drain_valid_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0
                    && let Ok(valid) = std::str::from_utf8(&pending[..valid_len])
                {
                    out.push_str(valid);
                }
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..valid_len + bad_len);
                } else {
                    if valid_len > 0 {
                        pending.drain(..valid_len);
                    }
                    break;
                }
            }
        }
    }
    assert!(pending.len() < 4);
    assert!(std::str::from_utf8(out.as_bytes()).is_ok());
    out
}

fn apply_merge_in_place(ids: &mut Vec<u32>, left: u32, right: u32, merged: u32) {
    assert!(ids.len() >= 2);
    let before = ids.len();
    let mut read_idx: usize = 0;
    let mut write_idx: usize = 0;

    while read_idx < ids.len() {
        if read_idx + 1 < ids.len() && ids[read_idx] == left && ids[read_idx + 1] == right {
            ids[write_idx] = merged;
            read_idx += 2;
        } else {
            ids[write_idx] = ids[read_idx];
            read_idx += 1;
        }
        write_idx += 1;
    }

    ids.truncate(write_idx);
    assert!(ids.len() < before);
}

pub fn build_gpt2_tables() -> ([char; BYTE_COUNT], [u16; GPT2_REVERSE_LEN]) {
    let mut b2c = ['\0'; BYTE_COUNT];
    let mut c2b = [UNMAPPED_BYTE; GPT2_REVERSE_LEN];
    let mut extra: u32 = 0;

    for byte_u32 in 0..256u32 {
        let byte = u8::try_from(byte_u32).unwrap_or(0);
        let code = if is_direct_gpt2_byte(byte) {
            byte_u32
        } else {
            let mapped = 256 + extra;
            extra += 1;
            mapped
        };
        let ch = char::from_u32(code).unwrap_or('\0');
        let idx = usize::from(byte);
        let rev_idx = usize::try_from(code).unwrap_or(0);
        b2c[idx] = ch;
        c2b[rev_idx] = u16::from(byte);
    }

    assert_eq!(extra, 68);
    assert_eq!(b2c[usize::from(b' ')], '\u{0120}');
    (b2c, c2b)
}

fn is_direct_gpt2_byte(byte: u8) -> bool {
    let direct = (0x21..=0x7E).contains(&byte)
        || (0xA1..=0xAC).contains(&byte)
        || (0xAE..=0xFF).contains(&byte);
    let excluded = byte <= 0x20 || (0x7F..=0xA0).contains(&byte) || byte == 0xAD;
    assert_ne!(direct, excluded);
    assert!(usize::from(byte) < BYTE_COUNT);
    direct
}

fn build_token_index(tokens: &[String]) -> Result<HashMap<&str, u32>, CodecError> {
    assert!(!tokens.is_empty());
    let mut map = HashMap::with_capacity(tokens.len());
    for (idx, token) in tokens.iter().enumerate() {
        let id = u32::try_from(idx)
            .map_err(|_| CodecError::InvalidGguf("token index exceeds u32".to_owned()))?;
        map.insert(token.as_str(), id);
    }
    assert!(!map.is_empty());
    Ok(map)
}

fn build_byte_to_token(
    b2c: &[char; BYTE_COUNT],
    token_to_id: &HashMap<&str, u32>,
) -> Result<[u32; BYTE_COUNT], CodecError> {
    assert_eq!(b2c.len(), BYTE_COUNT);
    let mut table = [0u32; BYTE_COUNT];
    let mut buf = [0u8; 4];

    for (idx, &ch) in b2c.iter().enumerate() {
        let encoded = ch.encode_utf8(&mut buf);
        let &id = token_to_id.get(encoded).ok_or_else(|| {
            CodecError::InvalidGguf(format!("missing single-byte token for byte {idx}"))
        })?;
        table[idx] = id;
    }

    assert_eq!(table.len(), BYTE_COUNT);
    Ok(table)
}

fn build_token_bytes(
    tokens: &[String],
    token_types: &[i32],
    c2b: &[u16; GPT2_REVERSE_LEN],
) -> Result<Vec<Vec<u8>>, CodecError> {
    assert_eq!(tokens.len(), token_types.len());
    let mut out = Vec::with_capacity(tokens.len());

    for (idx, token) in tokens.iter().enumerate() {
        if token_types[idx] == TOKEN_TYPE_NORMAL {
            let mut decoded = Vec::with_capacity(token.len());
            for ch in token.chars() {
                let code = usize::try_from(u32::from(ch)).unwrap_or(GPT2_REVERSE_LEN);
                if code >= GPT2_REVERSE_LEN || c2b[code] == UNMAPPED_BYTE {
                    return Err(CodecError::InvalidGguf(format!(
                        "normal token {idx} has non-gpt2 char U+{:04X}",
                        u32::from(ch)
                    )));
                }
                let byte = u8::try_from(c2b[code]).unwrap_or(0);
                decoded.push(byte);
            }
            out.push(decoded);
        } else {
            out.push(token.as_bytes().to_vec());
        }
    }

    assert_eq!(out.len(), tokens.len());
    Ok(out)
}

fn build_merge_table(
    merges: &[String],
    token_to_id: &HashMap<&str, u32>,
) -> Result<MergeTable, CodecError> {
    assert!(!token_to_id.is_empty());
    let mut table = HashMap::with_capacity_and_hasher(merges.len(), PairBuildHasher);
    let mut scratch = String::new();

    for (idx, merge) in merges.iter().enumerate() {
        let Some((lhs, rhs)) = merge.split_once(' ') else {
            return Err(CodecError::InvalidGguf(format!(
                "invalid merge entry at {idx}"
            )));
        };
        let rank = u32::try_from(idx)
            .map_err(|_| CodecError::InvalidGguf("merge rank exceeds u32".to_owned()))?;
        let Some(&left_id) = token_to_id.get(lhs) else {
            continue;
        };
        let Some(&right_id) = token_to_id.get(rhs) else {
            continue;
        };
        scratch.clear();
        scratch.push_str(lhs);
        scratch.push_str(rhs);
        let Some(&merged_id) = token_to_id.get(scratch.as_str()) else {
            continue;
        };
        table
            .entry((left_id, right_id))
            .or_insert((rank, merged_id));
    }

    assert!(table.len() <= merges.len());
    Ok(table)
}

fn build_special_index(tokens: &[String], token_types: &[i32]) -> Result<SpecialIndex, CodecError> {
    assert_eq!(tokens.len(), token_types.len());
    let mut specials = Vec::new();
    let mut first_byte = [false; BYTE_COUNT];

    for (idx, &tok_type) in token_types.iter().enumerate() {
        if tok_type == TOKEN_TYPE_CONTROL {
            let id = u32::try_from(idx)
                .map_err(|_| CodecError::InvalidGguf("special token id exceeds u32".to_owned()))?;
            let text = &tokens[idx];
            if let Some(&b0) = text.as_bytes().first() {
                first_byte[usize::from(b0)] = true;
                specials.push((text.clone(), id));
            }
        }
    }

    specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
    assert!(specials.len() <= tokens.len());
    Ok((specials, first_byte))
}

pub fn split_pretokens(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut pos: usize = 0;
    while pos < text.len() {
        let step = next_pretoken_len(&text[pos..]);
        assert!(step > 0);
        pieces.push(&text[pos..pos + step]);
        pos += step;
    }
    assert_eq!(pos, text.len());
    pieces
}

// Ordered alternatives from llama.cpp's GPT4O pretokenizer. The last whitespace
// alternative's negative lookahead is handled in Rust (the regex crate has no lookaround).
static INKLING_PRETOKEN: LazyLock<Regex> = LazyLock::new(|| {
    let pattern = concat!(
        r"\A(?:",
        r"(?:[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]*[\p{Ll}\p{Lm}\p{Lo}\pM]+",
        r"|[^\r\n\pL\pN]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\pM]+[\p{Ll}\p{Lm}\p{Lo}\pM]*)",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"|\pN{1,3}| ?[^\s\pL\pN]+[\r\n/]*|\s*[\r\n]+|(?P<spaces>\s+))",
    );
    match Regex::new(pattern) {
        Ok(regex) => regex,
        Err(err) => unreachable!("invalid Inkling pretokenizer: {err}"),
    }
});

fn inkling_pretoken_len(rest: &str) -> usize {
    let Some(captures) = INKLING_PRETOKEN.captures(rest) else {
        return rest.chars().next().map_or(0, char::len_utf8);
    };
    let end = captures.get(0).map_or(0, |m| m.end());
    if end < rest.len() && captures.name("spaces").is_some() {
        let prev = rest[..end].char_indices().next_back().map_or(0, |(i, _)| i);
        if prev != 0 {
            return prev;
        }
    }
    end
}

fn next_pretoken_len(rest: &str) -> usize {
    assert!(!rest.is_empty());
    if let Some(len) = next_pretoken_len_ascii(rest.as_bytes()) {
        assert!(len > 0 && len <= rest.len());
        return len;
    }
    if let Some(len) = match_contraction(rest) {
        assert!(len <= rest.len());
        return len;
    }
    if let Some(len) = match_word(rest) {
        assert!(len <= rest.len());
        return len;
    }
    if let Some(len) = match_digit(rest) {
        assert!(len <= rest.len());
        return len;
    }
    if let Some(len) = match_punct(rest) {
        assert!(len <= rest.len());
        return len;
    }
    let len = match_whitespace(rest);
    assert!(len > 0);
    assert!(len <= rest.len());
    len
}

/// Fast ASCII-only pretokenizer matching the exact rules of the Unicode functions below.
/// Returns `None` whenever a non-ASCII byte (`>= 0x80`) could affect the token boundary.
fn next_pretoken_len_ascii(bytes: &[u8]) -> Option<usize> {
    let b0 = bytes[0];
    if b0 >= 0x80 {
        return None;
    }
    // 1. Contractions: 're, 've, 'll, 's, 't, 'm, 'd
    if b0 == b'\'' {
        if bytes.len() >= 3 {
            let b1 = bytes[1].to_ascii_lowercase();
            let b2 = bytes[2].to_ascii_lowercase();
            if matches!((b1, b2), (b'r' | b'v', b'e') | (b'l', b'l')) {
                return Some(3);
            }
        }
        if bytes.len() >= 2 {
            let b1 = bytes[1].to_ascii_lowercase();
            if matches!(b1, b's' | b't' | b'm' | b'd') {
                return Some(2);
            }
        }
    }
    // 2. Word: optional single non-CR/LF/digit byte followed by ASCII letters
    let word_start = if b0.is_ascii_alphabetic() {
        Some(0)
    } else if b0 != b'\r' && b0 != b'\n' && !b0.is_ascii_digit() {
        if bytes.len() >= 2 {
            let b1 = bytes[1];
            if b1 >= 0x80 {
                return None;
            }
            b1.is_ascii_alphabetic().then_some(1)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(start) = word_start {
        let mut end = start + 1;
        while end < bytes.len() {
            let b = bytes[end];
            if b >= 0x80 {
                return None;
            }
            if !b.is_ascii_alphabetic() {
                break;
            }
            end += 1;
        }
        return Some(end);
    }
    // 3. Single ASCII digit
    if b0.is_ascii_digit() {
        return Some(1);
    }
    // 4. Punctuation: optional leading space + 1+ non-ws/non-alnum + trailing CR/LF
    let p_start = usize::from(b0 == b' ');
    if p_start < bytes.len() {
        let p0 = bytes[p_start];
        if p0 >= 0x80 {
            return None;
        }
        if is_ascii_punct_like(p0) {
            let mut end = p_start + 1;
            while end < bytes.len() {
                let b = bytes[end];
                if b >= 0x80 {
                    return None;
                }
                if !is_ascii_punct_like(b) {
                    break;
                }
                end += 1;
            }
            while end < bytes.len() && (bytes[end] == b'\r' || bytes[end] == b'\n') {
                end += 1;
            }
            return Some(end);
        }
    }
    // 5. Whitespace
    let mut last_nl_end: Option<usize> = None;
    let mut prev_ws_end: usize = 0;
    let mut total_ws_end: usize = 0;
    for (idx, &b) in bytes.iter().enumerate() {
        if b >= 0x80 {
            return None;
        }
        if !is_ascii_ws(b) {
            break;
        }
        prev_ws_end = total_ws_end;
        total_ws_end = idx + 1;
        if b == b'\r' || b == b'\n' {
            last_nl_end = Some(total_ws_end);
        }
    }
    if let Some(nl_end) = last_nl_end {
        return Some(nl_end);
    }
    if total_ws_end == bytes.len() {
        return Some(total_ws_end);
    }
    if prev_ws_end > 0 {
        return Some(prev_ws_end);
    }
    (total_ws_end > 0).then_some(total_ws_end)
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b'\t'..=b'\r' | b' ')
}

#[inline]
fn is_ascii_punct_like(b: u8) -> bool {
    !is_ascii_ws(b) && !b.is_ascii_alphabetic() && !b.is_ascii_digit()
}

fn match_contraction(rest: &str) -> Option<usize> {
    assert!(!rest.is_empty());
    let bytes = rest.as_bytes();
    if bytes[0] != b'\'' {
        assert_ne!(bytes[0], b'\'');
        return None;
    }
    if bytes.len() >= 3 {
        let b1 = bytes[1].to_ascii_lowercase();
        let b2 = bytes[2].to_ascii_lowercase();
        if matches!((b1, b2), (b'r' | b'v', b'e') | (b'l', b'l')) {
            assert!(rest.len() >= 3);
            return Some(3);
        }
    }
    if bytes.len() >= 2 {
        let b1 = bytes[1].to_ascii_lowercase();
        if matches!(b1, b's' | b't' | b'm' | b'd') {
            assert!(rest.len() >= 2);
            return Some(2);
        }
    }
    assert_eq!(bytes[0], b'\'');
    None
}

fn match_word(rest: &str) -> Option<usize> {
    assert!(!rest.is_empty());
    let mut chars = rest.char_indices();
    let (_, first) = chars.next()?;
    let letter_start = if first.is_alphabetic() {
        0
    } else if first != '\r' && first != '\n' && !first.is_numeric() {
        let (next_idx, second) = chars.next()?;
        if !second.is_alphabetic() {
            return None;
        }
        next_idx
    } else {
        return None;
    };

    let mut end = letter_start;
    for (idx, ch) in rest[letter_start..].char_indices() {
        if !ch.is_alphabetic() {
            break;
        }
        end = letter_start + idx + ch.len_utf8();
    }
    assert!(end > letter_start);
    Some(end)
}

fn match_digit(rest: &str) -> Option<usize> {
    assert!(!rest.is_empty());
    let first = rest.chars().next()?;
    if first.is_numeric() {
        let len = first.len_utf8();
        assert!(len > 0);
        return Some(len);
    }
    assert!(!first.is_numeric());
    None
}

fn match_punct(rest: &str) -> Option<usize> {
    assert!(!rest.is_empty());
    let start = usize::from(rest.starts_with(' '));
    let after = &rest[start..];
    let mut end = start;
    let mut saw_punct = false;

    for (idx, ch) in after.char_indices() {
        if is_punct_char(ch) {
            saw_punct = true;
            end = start + idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if !saw_punct {
        return None;
    }

    let mut final_end = end;
    for (idx, ch) in rest[end..].char_indices() {
        if ch == '\r' || ch == '\n' {
            final_end = end + idx + ch.len_utf8();
        } else {
            break;
        }
    }
    assert!(final_end > start);
    Some(final_end)
}

fn is_punct_char(ch: char) -> bool {
    let is_p = !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric();
    let is_other = ch.is_whitespace() || ch.is_alphabetic() || ch.is_numeric();
    assert_ne!(is_p, is_other);
    assert!(ch.len_utf8() <= 4);
    is_p
}

fn match_whitespace(rest: &str) -> usize {
    assert!(!rest.is_empty());
    let mut last_nl_end: Option<usize> = None;
    let mut prev_ws_end: usize = 0;
    let mut total_ws_end: usize = 0;

    for (idx, ch) in rest.char_indices() {
        if !ch.is_whitespace() {
            break;
        }
        prev_ws_end = total_ws_end;
        total_ws_end = idx + ch.len_utf8();
        if ch == '\r' || ch == '\n' {
            last_nl_end = Some(total_ws_end);
        }
    }

    if let Some(nl_end) = last_nl_end {
        assert!(nl_end > 0);
        return nl_end;
    }
    if total_ws_end == rest.len() {
        assert!(total_ws_end > 0);
        return total_ws_end;
    }
    if prev_ws_end > 0 {
        assert!(prev_ws_end < total_ws_end);
        return prev_ws_end;
    }
    assert!(total_ws_end > 0);
    total_ws_end
}

fn utf8_char_len(first_byte: u8) -> usize {
    let len = if first_byte < 0x80 {
        1
    } else if first_byte < 0xE0 {
        2
    } else if first_byte < 0xF0 {
        3
    } else {
        4
    };
    assert!(len >= 1);
    assert!(len <= 4);
    len
}
