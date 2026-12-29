use core::fmt;
use serde::{Deserialize, Serialize};

pub const MAX_BATCH_LANES: u32 = 8;
pub const MAX_SPEC_TOKENS: u32 = 64;
pub const MAX_DRAFT_TOKENS: u32 = 7;
pub const MAX_PLD_DRAFT_TOKENS: u32 = 63;
pub const KV_PAGE_TOKENS: u32 = 32;
pub const DFLASH_BLOCK_SIZE: u32 = 8;
pub const MAX_QUEUE_DEPTH: u32 = 256;
pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
pub const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RequestId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LaneId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PageId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SlotId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TokenId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        let params = Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 1.0,
            seed: 0,
        };
        assert!(params.temperature >= 0.0);
        assert!(params.top_p > 0.0);
        params
    }
}

impl SamplingParams {
    pub fn validate(self) -> Result<(), CoreError> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreError::InvalidConfig);
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(CoreError::InvalidConfig);
        }
        assert!(self.temperature >= 0.0);
        assert!(self.top_p > 0.0);
        assert!(self.top_p <= 1.0);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    pub max_lanes: u32,
    pub max_kv_pages: u32,
    pub max_state_slots: u32,
    pub kv_page_tokens: u32,
    pub prefill_chunk_tokens: u32,
    pub ane_min_tokens: u32,
    pub idle_release_ms: u64,
    pub metal_budget_bytes: u64,
    pub host_reserve_bytes: u64,
    pub kv_page_bytes: u64,
    pub state_slot_bytes: u64,
    pub weights_bytes: u64,
    pub ane_bytes: u64,
    pub eos_token_id: u32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let cfg = Self {
            max_lanes: MAX_BATCH_LANES,
            max_kv_pages: 512,
            max_state_slots: 16,
            kv_page_tokens: KV_PAGE_TOKENS,
            prefill_chunk_tokens: 256,
            ane_min_tokens: 64,
            idle_release_ms: 30_000,
            metal_budget_bytes: 28 * 1024 * 1024 * 1024,
            host_reserve_bytes: 4 * 1024 * 1024 * 1024,
            kv_page_bytes: 1024 * 1024,
            state_slot_bytes: 16 * 1024 * 1024,
            weights_bytes: 20 * 1024 * 1024 * 1024,
            ane_bytes: 2 * 1024 * 1024 * 1024,
            eos_token_id: 151_645,
        };
        assert!(cfg.max_lanes <= MAX_BATCH_LANES);
        assert_eq!(cfg.kv_page_tokens, KV_PAGE_TOKENS);
        cfg
    }
}

impl EngineConfig {
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.max_lanes == 0 || self.max_lanes > MAX_BATCH_LANES {
            return Err(CoreError::InvalidConfig);
        }
        if self.max_kv_pages == 0 || self.max_state_slots < self.max_lanes {
            return Err(CoreError::InvalidConfig);
        }
        if self.kv_page_tokens != KV_PAGE_TOKENS {
            return Err(CoreError::InvalidConfig);
        }
        if self.prefill_chunk_tokens == 0
            || !self
                .prefill_chunk_tokens
                .is_multiple_of(self.kv_page_tokens)
        {
            return Err(CoreError::InvalidConfig);
        }
        if self.metal_budget_bytes == 0 || self.kv_page_bytes == 0 || self.state_slot_bytes == 0 {
            return Err(CoreError::InvalidConfig);
        }
        let Some(base_bytes) = self.weights_bytes.checked_add(self.ane_bytes) else {
            return Err(CoreError::InvalidConfig);
        };
        if base_bytes > self.metal_budget_bytes {
            return Err(CoreError::InvalidConfig);
        }
        assert!(self.max_lanes <= MAX_BATCH_LANES);
        assert!(base_bytes <= self.metal_budget_bytes);
        Ok(())
    }

    pub fn pages_for_tokens(&self, n_tokens: u32) -> u32 {
        assert_eq!(self.kv_page_tokens, KV_PAGE_TOKENS);
        let pages = n_tokens.div_ceil(self.kv_page_tokens);
        assert!(u64::from(pages) * u64::from(self.kv_page_tokens) >= u64::from(n_tokens));
        pages
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    Stop,
    Length,
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestPhase {
    Queued,
    Prefilling { prompt_cursor: u32 },
    Decoding { generated: u32 },
    Completed { finish_reason: FinishReason },
    Aborted,
}

impl RequestPhase {
    pub fn is_active(self) -> bool {
        let active = matches!(self, Self::Prefilling { .. } | Self::Decoding { .. });
        let terminal = self.is_terminal();
        if active {
            assert!(!terminal);
        }
        let non_active = matches!(self, Self::Queued | Self::Completed { .. } | Self::Aborted);
        assert_ne!(active, non_active);
        active
    }

    pub fn is_terminal(self) -> bool {
        let terminal = matches!(self, Self::Completed { .. } | Self::Aborted);
        let queued = matches!(self, Self::Queued);
        if terminal {
            assert!(!queued);
        }
        assert_eq!(
            terminal,
            matches!(self, Self::Completed { .. } | Self::Aborted)
        );
        terminal
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeightPhase {
    Loaded,
    Releasing,
    Released,
    Restoring,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoreError {
    InvalidConfig,
    QueueFull,
    OutOfMemory,
    UnknownRequest,
    InvalidState,
    InvalidPage,
    InvalidSlot,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::InvalidConfig => "invalid engine configuration",
            Self::QueueFull => "request queue is full",
            Self::OutOfMemory => "out of memory budget or pool capacity",
            Self::UnknownRequest => "unknown request id",
            Self::InvalidState => "invalid state transition",
            Self::InvalidPage => "invalid kv page id",
            Self::InvalidSlot => "invalid gdn state slot id",
        };
        assert!(!label.is_empty());
        assert!(label.is_ascii());
        f.write_str(label)
    }
}

impl std::error::Error for CoreError {}

pub fn fnv1a_bytes(seed: u64, bytes: &[u8]) -> u64 {
    const {
        assert!(FNV1A_PRIME != 0);
    }
    let mut hash = seed;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    if bytes.is_empty() {
        assert_eq!(hash, seed);
    }
    hash
}

pub fn fnv1a_u32_slice(seed: u64, values: &[u32]) -> u64 {
    const {
        assert!(FNV1A_PRIME != 0);
        assert!(FNV1A_OFFSET_BASIS != 0);
    }
    let mut hash = seed;
    for value in values {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV1A_PRIME);
        }
    }
    if values.is_empty() {
        assert_eq!(hash, seed);
    }
    hash
}
