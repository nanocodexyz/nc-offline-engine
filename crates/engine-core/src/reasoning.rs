//! Ends reasoning that repeats itself or runs past its budget, so the reply can start.
use crate::types::{FNV1A_OFFSET_BASIS, fnv1a_u32_slice};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Tokens that must match before a repeat is followed.
const ANCHOR_TOKENS: usize = 16;
/// A model often restates a passage two or three times and then moves on. Four times in a row,
/// word for word, does not end by itself under greedy decoding.
const LOOP_REPEATS: usize = 3;
/// Shorter repeats are ordinary in tables and in lists of numbers.
const LOOP_MIN_TOKENS: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningLimit {
    pub open_token: u32,
    pub close_token: u32,
    /// True for formats where the prompt itself opens a reasoning block.
    #[serde(default = "starts_open_by_default")]
    pub starts_open: bool,
    pub max_tokens: u32,
    /// What the engine writes to end the reasoning. It contains `close_token`.
    pub wrap_up: Vec<u32>,
}

const fn starts_open_by_default() -> bool {
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningStop {
    Loop,
    Budget,
}

/// Follows one request's reasoning across one or more model-formatted blocks.
#[derive(Debug, Clone)]
pub(crate) struct ReasoningGuard {
    limit: ReasoningLimit,
    open: bool,
    used: u32,
    tokens: Vec<u32>,
    anchors: HashMap<u64, usize>,
    period: usize,
    repeated: usize,
}

impl ReasoningGuard {
    pub(crate) fn new(limit: ReasoningLimit) -> Self {
        assert!(limit.wrap_up.contains(&limit.close_token));
        Self {
            open: limit.starts_open,
            limit,
            used: 0,
            tokens: Vec::new(),
            anchors: HashMap::new(),
            period: 0,
            repeated: 0,
        }
    }

    pub(crate) fn wrap_up(&self) -> &[u32] {
        &self.limit.wrap_up
    }

    pub(crate) fn observe(&mut self, token: u32) {
        if token == self.limit.open_token || token == self.limit.close_token {
            self.open = token == self.limit.open_token;
            self.tokens.clear();
            self.anchors.clear();
            self.period = 0;
            self.repeated = 0;
        } else if self.open {
            self.used = self.used.saturating_add(1);
            self.tokens.push(token);
            self.follow_repeat();
        }
    }

    pub(crate) fn stop(&self) -> Option<ReasoningStop> {
        if !self.open {
            return None;
        }
        let looping = self.period > 0
            && self.repeated >= LOOP_MIN_TOKENS
            && self.repeated >= self.period.saturating_mul(LOOP_REPEATS);
        if looping {
            return Some(ReasoningStop::Loop);
        }
        (self.used >= self.limit.max_tokens).then_some(ReasoningStop::Budget)
    }

    fn follow_repeat(&mut self) {
        let len = self.tokens.len();
        assert!(len > 0);
        if self.period > 0 && self.tokens[len - 1] == self.tokens[len - 1 - self.period] {
            self.repeated += 1;
        } else {
            self.period = 0;
            self.repeated = 0;
        }
        if len < ANCHOR_TOKENS {
            return;
        }
        let tail = &self.tokens[len - ANCHOR_TOKENS..];
        let earlier = self
            .anchors
            .insert(fnv1a_u32_slice(FNV1A_OFFSET_BASIS, tail), len);
        if self.period == 0
            && let Some(end) = earlier
            && self.tokens[end - ANCHOR_TOKENS..end] == *tail
        {
            self.period = len - end;
            self.repeated = ANCHOR_TOKENS;
        }
    }
}
