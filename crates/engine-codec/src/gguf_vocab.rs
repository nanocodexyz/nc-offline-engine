use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::error::CodecError;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const GGUF_VERSION_3: u32 = 3;
const READ_BUF_CAPACITY: usize = 1 << 20;
const SKIP_CHUNK_SIZE: usize = 8_192;
const MAX_KV_COUNT: u64 = 100_000;
const MAX_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 4_000_000;
const MAX_ARRAY_DEPTH: u32 = 4;

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_UNUSED: i32 = 5;

#[derive(Debug, Clone)]
pub struct GgufVocab {
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub token_types: Vec<i32>,
    pub eos_token_id: u32,
    pub padding_token_id: u32,
    pub chat_template: Option<String>,
    pub model_name: Option<String>,
    pub pre_tokenizer: Option<String>,
    pub architecture: Option<String>,
}

#[derive(Default)]
struct ParsedMeta {
    tokens: Option<Vec<String>>,
    merges: Option<Vec<String>>,
    token_types: Option<Vec<i32>>,
    eos_token_id: Option<u32>,
    padding_token_id: Option<u32>,
    chat_template: Option<String>,
    model_name: Option<String>,
    pre_tokenizer: Option<String>,
    architecture: Option<String>,
}

impl GgufVocab {
    pub fn load_from_path(path: &Path) -> Result<Self, CodecError> {
        assert!(!path.as_os_str().is_empty());
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(READ_BUF_CAPACITY, file);
        let vocab = Self::load_from_reader(reader)?;
        assert_eq!(vocab.tokens.len(), vocab.token_types.len());
        Ok(vocab)
    }

    pub fn load_from_reader<R: Read>(mut reader: R) -> Result<Self, CodecError> {
        let kv_count = read_header(&mut reader)?;
        let mut meta = ParsedMeta::default();
        let mut parsed_count: u64 = 0;

        for _ in 0..kv_count {
            let key = read_gguf_string(&mut reader)?;
            let value_type = read_u32(&mut reader)?;
            read_kv_entry(&mut reader, &key, value_type, &mut meta)?;
            parsed_count += 1;
        }

        assert_eq!(parsed_count, kv_count);
        let vocab = finalize_vocab(meta)?;
        assert!(!vocab.tokens.is_empty());
        Ok(vocab)
    }

    pub fn vocab_size(&self) -> u32 {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let size = u32::try_from(self.tokens.len()).unwrap_or(u32::MAX);
        assert!(size > 0);
        size
    }

    pub fn is_special_token(&self, token_id: u32) -> bool {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let Ok(idx) = usize::try_from(token_id) else {
            return false;
        };
        let is_ctrl = self.token_types.get(idx).copied() == Some(TOKEN_TYPE_CONTROL);
        if is_ctrl {
            assert!(idx < self.tokens.len());
        }
        is_ctrl
    }

    pub fn control_tokens(&self) -> Vec<(u32, &str)> {
        assert_eq!(self.tokens.len(), self.token_types.len());
        let mut out = Vec::new();
        for (idx, tok_type) in self.token_types.iter().enumerate() {
            if *tok_type == TOKEN_TYPE_CONTROL
                && let Ok(id) = u32::try_from(idx)
            {
                out.push((id, self.tokens[idx].as_str()));
            }
        }
        assert!(out.len() <= self.tokens.len());
        out
    }
}

fn finalize_vocab(meta: ParsedMeta) -> Result<GgufVocab, CodecError> {
    let tokens = meta
        .tokens
        .ok_or_else(|| CodecError::MissingMetadata("tokenizer.ggml.tokens".to_owned()))?;
    let merges = meta
        .merges
        .ok_or_else(|| CodecError::MissingMetadata("tokenizer.ggml.merges".to_owned()))?;
    let token_types = meta
        .token_types
        .ok_or_else(|| CodecError::MissingMetadata("tokenizer.ggml.token_type".to_owned()))?;
    let eos_token_id = meta
        .eos_token_id
        .ok_or_else(|| CodecError::MissingMetadata("tokenizer.ggml.eos_token_id".to_owned()))?;
    let padding_token_id = meta
        .padding_token_id
        .ok_or_else(|| CodecError::MissingMetadata("tokenizer.ggml.padding_token_id".to_owned()))?;

    if tokens.is_empty() {
        return Err(CodecError::InvalidGguf("empty token vocabulary".to_owned()));
    }
    if tokens.len() != token_types.len() {
        return Err(CodecError::InvalidGguf(format!(
            "token count {} does not match token_type count {}",
            tokens.len(),
            token_types.len()
        )));
    }
    if u32::try_from(tokens.len()).is_err() {
        return Err(CodecError::InvalidGguf("vocab exceeds u32".to_owned()));
    }

    assert!(!tokens.is_empty());
    assert_eq!(tokens.len(), token_types.len());
    Ok(GgufVocab {
        tokens,
        merges,
        token_types,
        eos_token_id,
        padding_token_id,
        chat_template: meta.chat_template,
        model_name: meta.model_name,
        pre_tokenizer: meta.pre_tokenizer,
        architecture: meta.architecture,
    })
}

fn read_header<R: Read>(reader: &mut R) -> Result<u64, CodecError> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(CodecError::InvalidGguf("bad GGUF magic".to_owned()));
    }
    let version = read_u32(reader)?;
    if version != GGUF_VERSION_3 {
        return Err(CodecError::InvalidGguf(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let _tensor_count = read_u64(reader)?;
    let kv_count = read_u64(reader)?;
    if kv_count > MAX_KV_COUNT {
        return Err(CodecError::InvalidGguf(format!(
            "kv count {kv_count} exceeds limit"
        )));
    }
    assert_eq!(version, GGUF_VERSION_3);
    assert!(kv_count <= MAX_KV_COUNT);
    Ok(kv_count)
}

fn read_kv_entry<R: Read>(
    reader: &mut R,
    key: &str,
    value_type: u32,
    meta: &mut ParsedMeta,
) -> Result<(), CodecError> {
    assert!(!key.is_empty());
    match key {
        "tokenizer.ggml.tokens" => {
            meta.tokens = Some(read_string_array_kv(reader, value_type, key)?);
        }
        "tokenizer.ggml.merges" => {
            meta.merges = Some(read_string_array_kv(reader, value_type, key)?);
        }
        "tokenizer.ggml.token_type" => {
            meta.token_types = Some(read_i32_array_kv(reader, value_type, key)?);
        }
        "tokenizer.ggml.eos_token_id" => {
            meta.eos_token_id = Some(read_token_id_kv(reader, value_type, key)?);
        }
        "tokenizer.ggml.padding_token_id" => {
            meta.padding_token_id = Some(read_token_id_kv(reader, value_type, key)?);
        }
        "tokenizer.chat_template" if value_type == GGUF_TYPE_STRING => {
            meta.chat_template = Some(read_gguf_string(reader)?);
        }
        "general.architecture" if value_type == GGUF_TYPE_STRING => {
            meta.architecture = Some(read_gguf_string(reader)?);
        }
        "general.name" if value_type == GGUF_TYPE_STRING => {
            meta.model_name = Some(read_gguf_string(reader)?);
        }
        "tokenizer.ggml.pre" if value_type == GGUF_TYPE_STRING => {
            meta.pre_tokenizer = Some(read_gguf_string(reader)?);
        }
        _ => {
            skip_value(reader, value_type, 0)?;
        }
    }
    assert!(value_type <= GGUF_TYPE_FLOAT64);
    Ok(())
}

fn read_token_id_kv<R: Read>(
    reader: &mut R,
    value_type: u32,
    key: &str,
) -> Result<u32, CodecError> {
    assert!(!key.is_empty());
    let id = match value_type {
        GGUF_TYPE_UINT32 => read_u32(reader)?,
        GGUF_TYPE_INT32 => {
            let signed = read_i32(reader)?;
            u32::try_from(signed).map_err(|_| {
                CodecError::InvalidGguf(format!("negative token id for {key}: {signed}"))
            })?
        }
        _ => {
            return Err(CodecError::InvalidGguf(format!(
                "unexpected type {value_type} for {key}"
            )));
        }
    };
    assert!(matches!(value_type, GGUF_TYPE_UINT32 | GGUF_TYPE_INT32));
    Ok(id)
}

fn read_string_array_kv<R: Read>(
    reader: &mut R,
    value_type: u32,
    key: &str,
) -> Result<Vec<String>, CodecError> {
    assert!(!key.is_empty());
    if value_type != GGUF_TYPE_ARRAY {
        return Err(CodecError::InvalidGguf(format!(
            "expected array for {key}, got type {value_type}"
        )));
    }
    let elem_type = read_u32(reader)?;
    let count_u64 = read_u64(reader)?;
    if elem_type != GGUF_TYPE_STRING {
        return Err(CodecError::InvalidGguf(format!(
            "expected string array for {key}, got elem type {elem_type}"
        )));
    }
    let count = validate_array_len(count_u64, key)?;
    let mut items = Vec::with_capacity(count);
    for _ in 0..count {
        items.push(read_gguf_string(reader)?);
    }
    assert_eq!(items.len(), count);
    Ok(items)
}

fn read_i32_array_kv<R: Read>(
    reader: &mut R,
    value_type: u32,
    key: &str,
) -> Result<Vec<i32>, CodecError> {
    assert!(!key.is_empty());
    if value_type != GGUF_TYPE_ARRAY {
        return Err(CodecError::InvalidGguf(format!(
            "expected array for {key}, got type {value_type}"
        )));
    }
    let elem_type = read_u32(reader)?;
    let count_u64 = read_u64(reader)?;
    if elem_type != GGUF_TYPE_INT32 && elem_type != GGUF_TYPE_UINT32 {
        return Err(CodecError::InvalidGguf(format!(
            "expected i32/u32 array for {key}, got elem type {elem_type}"
        )));
    }
    let count = validate_array_len(count_u64, key)?;
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| CodecError::InvalidGguf(format!("byte length overflow for {key}")))?;
    let mut raw = vec![0u8; byte_len];
    reader.read_exact(&mut raw)?;

    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(4) {
        let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let val = if elem_type == GGUF_TYPE_INT32 {
            i32::from_le_bytes(arr)
        } else {
            let unsigned = u32::from_le_bytes(arr);
            i32::try_from(unsigned)
                .map_err(|_| CodecError::InvalidGguf(format!("u32 value exceeds i32 in {key}")))?
        };
        out.push(val);
    }
    assert_eq!(out.len(), count);
    Ok(out)
}

fn skip_value<R: Read>(reader: &mut R, value_type: u32, depth: u32) -> Result<(), CodecError> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(CodecError::InvalidGguf(
            "nested array depth exceeded".to_owned(),
        ));
    }
    assert!(depth <= MAX_ARRAY_DEPTH);
    if let Some(size) = scalar_byte_size(value_type) {
        skip_exact(reader, size)?;
        assert!(size <= 8);
        return Ok(());
    }
    match value_type {
        GGUF_TYPE_STRING => {
            let len = read_u64(reader)?;
            if len > MAX_STRING_BYTES {
                return Err(CodecError::InvalidGguf(
                    "string exceeds max length".to_owned(),
                ));
            }
            skip_exact(reader, len)?;
        }
        GGUF_TYPE_ARRAY => {
            skip_array(reader, depth)?;
        }
        _ => {
            return Err(CodecError::InvalidGguf(format!(
                "unknown GGUF value type {value_type}"
            )));
        }
    }
    assert!(matches!(value_type, GGUF_TYPE_STRING | GGUF_TYPE_ARRAY));
    Ok(())
}

fn skip_array<R: Read>(reader: &mut R, depth: u32) -> Result<(), CodecError> {
    assert!(depth <= MAX_ARRAY_DEPTH);
    let elem_type = read_u32(reader)?;
    let count = read_u64(reader)?;
    if count > MAX_ARRAY_ITEMS {
        return Err(CodecError::InvalidGguf(
            "array exceeds max items".to_owned(),
        ));
    }
    if let Some(elem_size) = scalar_byte_size(elem_type) {
        assert!(elem_size >= 1);
        let total = count
            .checked_mul(elem_size)
            .ok_or_else(|| CodecError::InvalidGguf("array byte size overflow".to_owned()))?;
        skip_exact(reader, total)?;
        assert!(total >= count);
        return Ok(());
    }
    for _ in 0..count {
        skip_value(reader, elem_type, depth + 1)?;
    }
    assert!(count <= MAX_ARRAY_ITEMS);
    Ok(())
}

fn scalar_byte_size(value_type: u32) -> Option<u64> {
    let size = match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    };
    assert!(size.unwrap_or(0) <= 8);
    if size.is_some() {
        assert!(value_type <= GGUF_TYPE_FLOAT64);
    }
    size
}

fn validate_array_len(count: u64, key: &str) -> Result<usize, CodecError> {
    assert!(!key.is_empty());
    if count > MAX_ARRAY_ITEMS {
        return Err(CodecError::InvalidGguf(format!(
            "array {key} length {count} exceeds limit"
        )));
    }
    let len = usize::try_from(count)
        .map_err(|_| CodecError::InvalidGguf(format!("array {key} exceeds usize")))?;
    assert_eq!(u64::try_from(len).unwrap_or(u64::MAX), count);
    Ok(len)
}

fn read_gguf_string<R: Read>(reader: &mut R) -> Result<String, CodecError> {
    let len_u64 = read_u64(reader)?;
    if len_u64 > MAX_STRING_BYTES {
        return Err(CodecError::InvalidGguf(format!(
            "string length {len_u64} exceeds limit"
        )));
    }
    let len = usize::try_from(len_u64)
        .map_err(|_| CodecError::InvalidGguf("string length exceeds usize".to_owned()))?;
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes)?;
    assert_eq!(bytes.len(), len);
    let text = String::from_utf8(bytes)?;
    assert_eq!(text.len(), len);
    Ok(text)
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, CodecError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    assert_eq!(buf.len(), 4);
    let val = u32::from_le_bytes(buf);
    assert_eq!(val.to_le_bytes(), buf);
    Ok(val)
}

fn read_i32<R: Read>(reader: &mut R) -> Result<i32, CodecError> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    assert_eq!(buf.len(), 4);
    let val = i32::from_le_bytes(buf);
    assert_eq!(val.to_le_bytes(), buf);
    Ok(val)
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, CodecError> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    assert_eq!(buf.len(), 8);
    let val = u64::from_le_bytes(buf);
    assert_eq!(val.to_le_bytes(), buf);
    Ok(val)
}

fn skip_exact<R: Read>(reader: &mut R, mut remaining: u64) -> Result<(), CodecError> {
    let mut scratch = [0u8; SKIP_CHUNK_SIZE];
    assert_eq!(scratch.len(), SKIP_CHUNK_SIZE);
    while remaining > 0 {
        let step_u64 = remaining.min(u64::try_from(SKIP_CHUNK_SIZE).unwrap_or(65_536));
        let step = usize::try_from(step_u64).unwrap_or(SKIP_CHUNK_SIZE);
        reader.read_exact(&mut scratch[..step])?;
        remaining -= step_u64;
    }
    assert_eq!(remaining, 0);
    Ok(())
}
