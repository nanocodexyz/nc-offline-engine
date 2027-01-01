//! The prefix cache on disk, used the way the server's worker thread uses it: what is about to be
//! evicted is saved first, and a request about to start loads what the disk has and memory lost.
use crate::device::{Device, SavedState};
use engine_core::disk_index::{DiskIndex, DiskPrefix, MIN_SPILL_TOKENS};
use engine_core::scheduler::{MIN_SSD_PREFIX_TOKENS, Scheduler};
use engine_core::types::{KV_PAGE_TOKENS, PageId, SlotId};
use std::collections::BTreeMap;

pub(crate) struct Disk {
    index: DiskIndex,
    files: BTreeMap<DiskPrefix, SavedState>,
    /// Least recently used first.
    order: Vec<DiskPrefix>,
    max_bytes: u64,
    page_bytes: u64,
    slot_bytes: u64,
}

/// Bytes moved by each HAL call.
pub(crate) type Transfers = Vec<u64>;

fn len_usize(raw: u32) -> usize {
    usize::try_from(raw).unwrap_or(usize::MAX)
}

impl Disk {
    pub(crate) fn new(max_bytes: u64, page_bytes: u64, slot_bytes: u64) -> Self {
        Self {
            index: DiskIndex::default(),
            files: BTreeMap::new(),
            order: Vec::new(),
            max_bytes,
            page_bytes,
            slot_bytes,
        }
    }

    fn bytes_of(&self, file: DiskPrefix) -> u64 {
        u64::from(file.pages - file.base) * self.page_bytes + self.slot_bytes
    }

    fn delete(&mut self, file: DiskPrefix) {
        self.index.remove(file);
        let _ = self.files.remove(&file);
        self.order.retain(|other| *other != file);
    }

    /// A file counts as used after every file that builds on it.
    fn touch(&mut self, chain: &[DiskPrefix]) {
        self.order.retain(|file| !chain.contains(file));
        self.order.extend(chain.iter().rev());
    }

    /// Saves the state after `prefix`, leaving out the pages other files already hold.
    pub(crate) fn store(
        &mut self,
        device: &mut Device,
        prefix: &[u32],
        slot: SlotId,
        kv_pages: &[PageId],
        min_new_tokens: u32,
    ) -> Option<u64> {
        let file = self.index.plan_save(prefix, min_new_tokens)?;
        let saved = device.save(slot, &kv_pages[len_usize(file.base)..]);
        let _ = self.files.insert(file, saved);
        self.index.insert(file);
        self.touch(&self.index.longest_chain(&[prefix, &[0]].concat()));
        while self.order.iter().map(|f| self.bytes_of(*f)).sum::<u64>() > self.max_bytes {
            self.delete(self.order[0]);
        }
        Some(self.bytes_of(file))
    }

    /// Saves everything the next scheduler action would evict.
    pub(crate) fn save_spills(
        &mut self,
        device: &mut Device,
        sched: &mut Scheduler,
        mut check: impl FnMut(&mut Device, &engine_core::scheduler::Spill) -> Result<(), String>,
    ) -> Result<Transfers, String> {
        let mut moved = Vec::new();
        while let Some(spill) = sched.next_spill() {
            check(device, &spill)?;
            moved.extend(self.store(
                device,
                &spill.tokens,
                spill.slot_id,
                &spill.kv_pages,
                MIN_SPILL_TOKENS,
            ));
        }
        Ok(moved)
    }

    /// Loads the longest prefix of the next request to start, when memory has clearly less of it.
    pub(crate) fn load_next(
        &mut self,
        device: &mut Device,
        sched: &mut Scheduler,
        now_ms: u64,
        file_is_bad: impl FnMut() -> bool,
    ) -> Transfers {
        match sched.next_admission() {
            Some((_, prompt)) if !self.index.is_empty() => {
                let prompt = prompt.to_vec();
                self.load(device, sched, &prompt, now_ms, file_is_bad)
            }
            _ => Vec::new(),
        }
    }

    pub(crate) fn load(
        &mut self,
        device: &mut Device,
        sched: &mut Scheduler,
        prompt: &[u32],
        now_ms: u64,
        mut file_is_bad: impl FnMut() -> bool,
    ) -> Transfers {
        let mut moved = Vec::new();
        loop {
            let chain = self.index.longest_chain(prompt);
            let Some(last) = chain.last().copied() else {
                return moved;
            };
            let cached = sched.find_ram_prefix_match_len(prompt);
            if last.token_len() < len_usize(cached + MIN_SSD_PREFIX_TOKENS) {
                return moved;
            }
            let prefix = &prompt[..last.token_len()];
            let resident = sched.resident_prefix_len(prefix) / KV_PAGE_TOKENS;
            let Some((slot, pages)) = sched.prepare_ssd_prefix_hydrate(prefix, now_ms) else {
                return moved;
            };
            let mut bad = None;
            for file in chain.iter().filter(|f| f.pages > resident || **f == last) {
                if file_is_bad() {
                    bad = Some(*file);
                    break;
                }
                let targets: Vec<Option<PageId>> = (file.base..file.pages)
                    .map(|page| (page >= resident).then(|| pages[len_usize(page)]))
                    .collect();
                if let Some(saved) = self.files.get(file) {
                    device.restore(slot, &targets, saved);
                }
                moved.push(self.bytes_of(*file));
            }
            let Some(bad) = bad else {
                sched.commit_ssd_prefix_hydrate(prefix, slot, &pages, now_ms);
                self.touch(&chain);
                return moved;
            };
            sched.abort_ssd_prefix_hydrate(slot, &pages);
            self.delete(bad);
        }
    }
}
