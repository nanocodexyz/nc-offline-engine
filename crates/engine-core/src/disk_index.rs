//! Which prefixes are on disk. A file holds the KV pages of a prefix from `base` on and the recurrent
//! state at its end. The pages before `base` are in the file that ends there, so a conversation that
//! grows writes only what it added.
use crate::types::{FNV1A_OFFSET_BASIS, KV_PAGE_TOKENS, fnv1a_u32_slice};
use std::collections::BTreeMap;

/// Losing fewer tokens than this costs about as much as the write that would keep them.
pub const MIN_SPILL_TOKENS: u32 = 512;
/// Every file carries a whole recurrent state, so a long chain reads much it does not need.
const MAX_CHAIN_FILES: usize = 8;
const PAGE_LEN: usize = KV_PAGE_TOKENS as usize;

/// One file: pages `base..pages` of the prefix whose first `pages` pages have this hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DiskPrefix {
    pub pages: u32,
    pub hash: u64,
    pub base: u32,
}

impl DiskPrefix {
    pub fn token_len(&self) -> usize {
        index(self.pages) * PAGE_LEN
    }
}

#[derive(Debug, Clone, Default)]
pub struct DiskIndex {
    /// (pages, hash) to base.
    files: BTreeMap<(u32, u64), u32>,
}

fn index(raw: u32) -> usize {
    usize::try_from(raw).unwrap_or(usize::MAX)
}

/// `hashes[i]` covers the first `i` pages of the tokens.
fn page_hashes(tokens: &[u32]) -> Vec<u64> {
    let mut hash = FNV1A_OFFSET_BASIS;
    let mut hashes = vec![hash];
    for chunk in tokens.chunks_exact(PAGE_LEN) {
        hash = fnv1a_u32_slice(hash, chunk);
        hashes.push(hash);
    }
    hashes
}

impl DiskIndex {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Adds a file, unless the same prefix is there already.
    pub fn insert(&mut self, file: DiskPrefix) {
        assert!(file.base < file.pages);
        let _ = self
            .files
            .entry((file.pages, file.hash))
            .or_insert(file.base);
    }

    pub fn remove(&mut self, file: DiskPrefix) {
        let _ = self.files.remove(&(file.pages, file.hash));
    }

    /// The files that restore the longest prefix of these tokens, first pages first. At least one
    /// token is left to compute, because only that gives a next token.
    pub fn longest_chain(&self, tokens: &[u32]) -> Vec<DiskPrefix> {
        if self.files.is_empty() || tokens.is_empty() {
            return Vec::new();
        }
        self.longest_covered(&page_hashes(&tokens[..tokens.len() - 1]))
    }

    /// The file that saves this whole prefix on top of what the disk already has. Nothing when that
    /// leaves out fewer than `min_new_tokens`.
    pub fn plan_save(&self, prefix: &[u32], min_new_tokens: u32) -> Option<DiskPrefix> {
        assert!(prefix.len().is_multiple_of(PAGE_LEN));
        let hashes = page_hashes(prefix);
        let chain = self.longest_covered(&hashes);
        let covered = chain.last().map_or(0, DiskPrefix::token_len);
        if prefix.len() - covered < index(min_new_tokens.max(1)) {
            return None;
        }
        // A full chain starts over after its first file.
        let on_top_of = if chain.len() < MAX_CHAIN_FILES {
            chain.last()
        } else {
            chain.first()
        };
        Some(DiskPrefix {
            pages: u32::try_from(hashes.len() - 1).ok()?,
            hash: *hashes.last()?,
            base: on_top_of.map_or(0, |file| file.pages),
        })
    }

    fn longest_covered(&self, hashes: &[u64]) -> Vec<DiskPrefix> {
        (1..hashes.len())
            .rev()
            .find_map(|pages| self.chain_to(hashes, pages))
            .unwrap_or_default()
    }

    /// The files that together hold the first `pages` pages, if none of them is missing.
    fn chain_to(&self, hashes: &[u64], pages: usize) -> Option<Vec<DiskPrefix>> {
        let mut chain = Vec::new();
        let mut end = pages;
        while end > 0 {
            let (pages, hash) = (u32::try_from(end).ok()?, *hashes.get(end)?);
            let base = *self.files.get(&(pages, hash))?;
            chain.push(DiskPrefix { pages, hash, base });
            end = index(base);
        }
        chain.reverse();
        Some(chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(pages: usize) -> Vec<u32> {
        (0..u32::try_from(pages * PAGE_LEN).unwrap_or(0)).collect()
    }

    /// Saves the first `pages` pages and returns the page the file starts at.
    fn save(disk: &mut DiskIndex, all: &[u32], pages: usize, min_new: u32) -> Option<u32> {
        let file = disk.plan_save(&all[..pages * PAGE_LEN], min_new)?;
        disk.insert(file);
        Some(file.base)
    }

    fn chain_ends(disk: &DiskIndex, tokens: &[u32]) -> Vec<u32> {
        disk.longest_chain(tokens).iter().map(|f| f.pages).collect()
    }

    #[test]
    fn a_growing_conversation_writes_only_what_it_added() {
        let mut disk = DiskIndex::default();
        let all = tokens(40);
        assert_eq!(save(&mut disk, &all, 20, 1), Some(0));
        assert_eq!(save(&mut disk, &all, 30, 1), Some(20));
        // 64 tokens more are not worth a file when 512 are asked for.
        assert_eq!(save(&mut disk, &all, 32, 512), None);
        assert_eq!(save(&mut disk, &all, 32, 64), Some(30));
        assert_eq!(save(&mut disk, &all, 32, 1), None);
        assert_eq!(chain_ends(&disk, &all), vec![20, 30, 32]);
        // The last token is never covered: something has to be computed.
        assert_eq!(chain_ends(&disk, &all[..32 * PAGE_LEN]), vec![20, 30]);
        let mut other = all.clone();
        other[22 * PAGE_LEN] += 1;
        assert_eq!(chain_ends(&disk, &other), vec![20]);
    }

    #[test]
    fn a_prefix_with_a_missing_file_is_not_offered() {
        let mut disk = DiskIndex::default();
        let all = tokens(40);
        for pages in [10, 20, 30] {
            assert!(save(&mut disk, &all, pages, 1).is_some());
        }
        let chain = disk.longest_chain(&all);
        disk.remove(chain[1]);
        assert_eq!(chain_ends(&disk, &all), vec![10]);
        assert_eq!(save(&mut disk, &all, 32, 1), Some(10));
        assert_eq!(chain_ends(&disk, &all), vec![10, 32]);
    }

    #[test]
    fn a_long_chain_starts_over_after_its_first_file() {
        let mut disk = DiskIndex::default();
        let all = tokens(60);
        for pages in 11..11 + MAX_CHAIN_FILES {
            assert!(save(&mut disk, &all, pages, 1).is_some());
        }
        assert_eq!(chain_ends(&disk, &all).len(), MAX_CHAIN_FILES);
        assert_eq!(save(&mut disk, &all, 30, 1), Some(11));
        assert_eq!(chain_ends(&disk, &all), vec![11, 30]);
    }
}
