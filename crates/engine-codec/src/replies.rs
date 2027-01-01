//! Remembers the token ids of recent replies.
//!
//! Many token sequences decode to the same text, and a model does not always write the one that the
//! tokenizer would choose. A client sends a reply back as text. Encoding that text again can give
//! other ids in the middle of the reply, and then the prefix cache is of no use from there on.

use std::sync::{Arc, Mutex};

use crate::chat_template::{FNV_OFFSET, PromptSegment, fnv_bytes};
use crate::tokenizer::Tokenizer;

/// 16 MiB, enough for the replies of about 60 conversations that fill a 64k context.
const MAX_REMEMBERED_TOKENS: usize = 4 * 1024 * 1024;
/// Keeps the search short when replies are tiny.
const MAX_REPLIES: usize = 4096;

#[derive(Debug)]
struct Reply {
    prompt_hash: u64,
    prompt_len: usize,
    ids: Arc<[u32]>,
}

#[derive(Debug)]
struct Inner {
    /// Least recently used first.
    replies: Vec<Reply>,
    tokens: usize,
}

/// Replies by the exact prompt they followed. So a reply only ever applies at the same place of the
/// same conversation, with the same tools and settings.
#[derive(Debug)]
pub struct ReplyMemory {
    inner: Mutex<Inner>,
    max_tokens: usize,
}

impl Default for ReplyMemory {
    fn default() -> Self {
        Self::with_limit(MAX_REMEMBERED_TOKENS)
    }
}

/// A run of text, or one control token. Text that merely spells a control token stays text.
#[derive(Debug, PartialEq, Eq)]
enum Piece {
    Text(Vec<u8>),
    Control(u32),
}

impl ReplyMemory {
    pub fn with_limit(max_tokens: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                replies: Vec::new(),
                tokens: 0,
            }),
            max_tokens,
        }
    }

    /// "ids" are all tokens the model produced after "prompt", controls included.
    pub fn remember(&self, prompt: &[u32], ids: &[u32]) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        if ids.is_empty() || ids.len() > self.max_tokens {
            return;
        }
        let reply = Reply {
            prompt_hash: hash_ids(FNV_OFFSET, prompt),
            prompt_len: prompt.len(),
            ids: Arc::from(ids),
        };
        let same = |r: &Reply| {
            (r.prompt_hash, r.prompt_len) == (reply.prompt_hash, reply.prompt_len)
                && r.ids == reply.ids
        };
        if let Some(at) = inner.replies.iter().position(same) {
            inner.forget(at);
        }
        inner.tokens += ids.len();
        inner.replies.push(reply);
        while inner.tokens > self.max_tokens || inner.replies.len() > MAX_REPLIES {
            inner.forget(0);
        }
    }

    /// The replies to this prompt, the latest first. They count as used.
    fn find(&self, prompt_hash: u64, prompt_len: usize) -> Vec<Arc<[u32]>> {
        let Ok(mut inner) = self.inner.lock() else {
            return Vec::new();
        };
        let fits = |r: &Reply| (r.prompt_hash, r.prompt_len) == (prompt_hash, prompt_len);
        inner.replies.sort_by_key(fits);
        let found = inner.replies.iter().rev().take_while(|r| fits(r));
        found.map(|r| Arc::clone(&r.ids)).collect()
    }
}

impl Inner {
    fn forget(&mut self, at: usize) {
        self.tokens -= self.replies.remove(at).ids.len();
    }
}

/// Encodes the assistant messages of one prompt with the ids of remembered replies.
pub(crate) struct ReplyEncoder<'a> {
    memory: &'a ReplyMemory,
    generation_prompt: &'a [u32],
    hash: u64,
    hashed: usize,
}

impl<'a> ReplyEncoder<'a> {
    pub(crate) fn new(memory: &'a ReplyMemory, generation_prompt: &'a [u32]) -> Self {
        Self {
            memory,
            generation_prompt,
            hash: FNV_OFFSET,
            hashed: 0,
        }
    }

    /// Appends the message to the prompt and returns true if "segments" render to exactly what the
    /// model wrote at this place. Otherwise it changes nothing.
    pub(crate) fn append(
        &mut self,
        tokenizer: &Tokenizer,
        segments: &[PromptSegment],
        prompt: &mut Vec<u32>,
    ) -> bool {
        self.hash = hash_ids(self.hash, &prompt[self.hashed..]);
        self.hashed = prompt.len();
        let replies = self.memory.find(
            hash_ids(self.hash, self.generation_prompt),
            prompt.len() + self.generation_prompt.len(),
        );
        if replies.is_empty() {
            return false;
        }
        let wanted = segment_pieces(tokenizer, segments);
        for reply in replies {
            let mut pieces = Vec::new();
            push_ids(tokenizer, self.generation_prompt, &mut pieces);
            push_ids(tokenizer, &reply, &mut pieces);
            // What follows is the end of the message, which a reply at its token limit lacks.
            let Some(end) = wanted.strip_prefix(pieces.as_slice()) else {
                continue;
            };
            if end.len() > 2 {
                continue;
            }
            prompt.extend_from_slice(self.generation_prompt);
            prompt.extend_from_slice(&reply);
            for piece in end {
                match piece {
                    Piece::Control(id) => prompt.push(*id),
                    Piece::Text(text) => {
                        tokenizer.encode_into(&String::from_utf8_lossy(text), false, prompt);
                    }
                }
            }
            return true;
        }
        false
    }
}

fn hash_ids(hash: u64, ids: &[u32]) -> u64 {
    ids.iter()
        .fold(hash, |h, id| fnv_bytes(h, &id.to_le_bytes()))
}

fn push_text(pieces: &mut Vec<Piece>, text: &[u8]) {
    match pieces.last_mut() {
        Some(Piece::Text(run)) => run.extend_from_slice(text),
        _ if text.is_empty() => {}
        _ => pieces.push(Piece::Text(text.to_vec())),
    }
}

fn push_ids(tokenizer: &Tokenizer, ids: &[u32], pieces: &mut Vec<Piece>) {
    for &id in ids {
        match tokenizer.token_bytes(id) {
            Some(bytes) if !tokenizer.is_special_or_pad(id) => push_text(pieces, bytes),
            _ => pieces.push(Piece::Control(id)),
        }
    }
}

fn segment_pieces(tokenizer: &Tokenizer, segments: &[PromptSegment]) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for segment in segments {
        match segment {
            PromptSegment::Framing(text) => {
                push_ids(tokenizer, &tokenizer.encode(text, true), &mut pieces);
            }
            PromptSegment::Data(text) => push_text(&mut pieces, text.as_bytes()),
        }
    }
    pieces
}
