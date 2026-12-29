//! What a real HAL keeps between calls: recurrent state per GDN slot and tokens per KV page. It only
//! does what it is told, so a scheduler that reuses the wrong slot or page is caught by content.
use engine_core::types::{FNV1A_OFFSET_BASIS, KV_PAGE_TOKENS, PageId, SlotId, fnv1a_u32_slice};

const PAGE_LEN: usize = KV_PAGE_TOKENS as usize;
const POISON: u64 = 0xdead_dead_dead_dead;

/// Token history folded into the slot's recurrent state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotState {
    len: usize,
    hash: u64,
}

const EMPTY_SLOT: SlotState = SlotState {
    len: 0,
    hash: FNV1A_OFFSET_BASIS,
};

/// KV depends on everything before it, so a page remembers the history it was computed after.
#[derive(Debug, Clone)]
struct PageState {
    after: u64,
    tokens: Vec<u32>,
}

pub(crate) struct Device {
    slots: Vec<SlotState>,
    pages: Vec<PageState>,
}

fn index(raw: u32) -> usize {
    usize::try_from(raw).unwrap_or(usize::MAX)
}

/// `chains[i]` is the hash of the first `i` pages of a token sequence.
pub(crate) fn extend_chains(chains: &mut Vec<u64>, tokens: &[u32]) {
    if chains.is_empty() {
        chains.push(FNV1A_OFFSET_BASIS);
    }
    while chains.len() * PAGE_LEN <= tokens.len() {
        let block = chains.len() - 1;
        let chunk = &tokens[block * PAGE_LEN..(block + 1) * PAGE_LEN];
        chains.push(fnv1a_u32_slice(chains[block], chunk));
    }
}

fn hash_of(chains: &[u64], tokens: &[u32], len: usize) -> u64 {
    let block = len / PAGE_LEN;
    fnv1a_u32_slice(chains[block], &tokens[block * PAGE_LEN..len])
}

impl Device {
    pub(crate) fn new(slots: u32, pages: u32) -> Self {
        Self {
            slots: vec![EMPTY_SLOT; index(slots)],
            pages: vec![
                PageState {
                    after: POISON,
                    tokens: Vec::new(),
                };
                index(pages)
            ],
        }
    }

    pub(crate) fn reset_slot(&mut self, slot: SlotId) {
        self.slots[index(slot.0)] = EMPTY_SLOT;
    }

    pub(crate) fn copy_slot(&mut self, src: SlotId, dst: SlotId) {
        self.slots[index(dst.0)] = self.slots[index(src.0)];
    }

    /// The slot and pages must hold exactly `tokens[..len]`.
    pub(crate) fn check(
        &self,
        slot: SlotId,
        kv_pages: &[PageId],
        tokens: &[u32],
        chains: &[u64],
        len: usize,
    ) -> Result<(), String> {
        let state = self.slots[index(slot.0)];
        if state.len != len || state.hash != hash_of(chains, tokens, len) {
            return Err(format!(
                "slot {} holds {} tokens of history, expected this request's first {len}{}",
                slot.0,
                state.len,
                if state.len == len {
                    " (another request's)"
                } else {
                    ""
                },
            ));
        }
        for (block, want) in tokens[..len].chunks(PAGE_LEN).enumerate() {
            let Some(page_id) = kv_pages.get(block) else {
                return Err(format!("no KV page for block {block}"));
            };
            let page = &self.pages[index(page_id.0)];
            if page.after != chains[block] || !page.tokens.starts_with(want) {
                return Err(format!(
                    "page {} at block {block} holds other KV",
                    page_id.0
                ));
            }
        }
        Ok(())
    }

    /// Runs `tokens` through the model starting where the slot's history ends.
    pub(crate) fn run(
        &mut self,
        slot: SlotId,
        kv_pages: &[PageId],
        tokens: &[u32],
    ) -> Result<(), String> {
        let slot_idx = index(slot.0);
        for &token in tokens {
            let state = self.slots[slot_idx];
            let (block, offset) = (state.len / PAGE_LEN, state.len % PAGE_LEN);
            let Some(page_id) = kv_pages.get(block) else {
                return Err(format!("write past the lane's {} pages", kv_pages.len()));
            };
            let page = &mut self.pages[index(page_id.0)];
            if offset == 0 {
                page.after = state.hash;
            }
            page.tokens.truncate(offset);
            page.tokens.push(token);
            self.slots[slot_idx] = SlotState {
                len: state.len + 1,
                hash: fnv1a_u32_slice(state.hash, &[token]),
            };
        }
        Ok(())
    }

    /// A HAL call that failed partway leaves garbage in everything it was writing.
    pub(crate) fn poison(&mut self, slot: SlotId, kv_pages: &[PageId], first_block: usize) {
        self.slots[index(slot.0)].hash = POISON;
        for page_id in kv_pages.iter().skip(first_block) {
            self.pages[index(page_id.0)].after = POISON;
        }
    }

    pub(crate) fn load(&mut self, slot: SlotId, kv_pages: &[PageId], tokens: &[u32]) {
        self.reset_slot(slot);
        let _ = self.run(slot, kv_pages, tokens);
    }
}
