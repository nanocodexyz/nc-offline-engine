use crate::CanaryFlags;
use crate::types::{
    CoreError, FNV1A_OFFSET_BASIS, KV_PAGE_TOKENS, PageId, fnv1a_bytes, fnv1a_u32_slice,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DISK_PREFIX_META_VERSION: u32 = 1;
const PAGE_BLOCK_LEN: usize = KV_PAGE_TOKENS as usize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MatchedPrefix {
    pub page_ids: Vec<PageId>,
    pub matched_tokens: u32,
    pub node_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPoolStats {
    pub free_pages: u32,
    pub pinned_pages: u32,
    pub cached_pages: u32,
    pub total_pages: u32,
    pub refcount_sum: u64,
    pub radix_nodes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskPrefixMeta {
    pub version: u32,
    pub page_tokens: u32,
    pub prefix_hash: u64,
    pub token_len: u32,
    pub page_hashes: Vec<u64>,
    pub checksum: u64,
}

impl DiskPrefixMeta {
    pub fn new(prefix_hash: u64, token_len: u32, page_hashes: Vec<u64>) -> Self {
        assert!(token_len.is_multiple_of(KV_PAGE_TOKENS));
        let mut meta = Self {
            version: DISK_PREFIX_META_VERSION,
            page_tokens: KV_PAGE_TOKENS,
            prefix_hash,
            token_len,
            page_hashes,
            checksum: 0,
        };
        meta.checksum = meta.compute_checksum();
        assert_eq!(meta.checksum, meta.compute_checksum());
        meta
    }

    pub fn compute_checksum(&self) -> u64 {
        assert!(self.page_tokens > 0);
        let mut hash = FNV1A_OFFSET_BASIS;
        hash = fnv1a_bytes(hash, &self.version.to_le_bytes());
        hash = fnv1a_bytes(hash, &self.page_tokens.to_le_bytes());
        hash = fnv1a_bytes(hash, &self.prefix_hash.to_le_bytes());
        hash = fnv1a_bytes(hash, &self.token_len.to_le_bytes());
        for page_hash in &self.page_hashes {
            hash = fnv1a_bytes(hash, &page_hash.to_le_bytes());
        }
        assert_ne!(hash, FNV1A_OFFSET_BASIS);
        assert!(self.page_tokens > 0);
        hash
    }

    pub fn verify(&self) -> bool {
        let Ok(page_count) = u32::try_from(self.page_hashes.len()) else {
            return false;
        };
        let Some(expected_tokens) = page_count.checked_mul(self.page_tokens) else {
            return false;
        };
        let valid_header = self.version == DISK_PREFIX_META_VERSION
            && self.page_tokens == KV_PAGE_TOKENS
            && self.token_len == expected_tokens;
        let expected_checksum = self.compute_checksum();
        let valid = valid_header && self.checksum == expected_checksum;
        assert_eq!(expected_checksum, self.compute_checksum());
        if valid {
            assert_eq!(self.version, DISK_PREFIX_META_VERSION);
        }
        valid
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PageEntry {
    allocated: bool,
    refcount: u32,
    token_hash: u64,
    lru_tick: u64,
    radix_node: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RadixNode {
    parent: Option<u32>,
    block_hash: u64,
    block_tokens: [u32; PAGE_BLOCK_LEN],
    page_id: Option<PageId>,
    children: BTreeMap<u64, Vec<u32>>,
    alive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RadixKvPool {
    max_pages: u32,
    allocated_pages: u32,
    pages: Vec<PageEntry>,
    free_stack: Vec<PageId>,
    nodes: Vec<RadixNode>,
    free_nodes: Vec<u32>,
    canary: CanaryFlags,
}

impl RadixKvPool {
    pub fn new(max_pages: u32, canary: CanaryFlags) -> Self {
        assert!(max_pages > 0);
        let Ok(cap) = usize::try_from(max_pages) else {
            unreachable!();
        };
        let pages = vec![
            PageEntry {
                allocated: false,
                refcount: 0,
                token_hash: 0,
                lru_tick: 0,
                radix_node: None,
            };
            cap
        ];
        let mut free_stack = Vec::with_capacity(cap);
        for idx in (0..max_pages).rev() {
            free_stack.push(PageId(idx));
        }
        let root = RadixNode {
            parent: None,
            block_hash: 0,
            block_tokens: [0; PAGE_BLOCK_LEN],
            page_id: None,
            children: BTreeMap::new(),
            alive: true,
        };
        let pool = Self {
            max_pages,
            allocated_pages: 0,
            pages,
            free_stack,
            nodes: vec![root],
            free_nodes: Vec::new(),
            canary,
        };
        assert_eq!(pool.pages.len(), cap);
        assert_eq!(pool.free_stack.len(), cap);
        pool
    }

    pub fn max_pages(&self) -> u32 {
        assert!(self.max_pages > 0);
        assert_eq!(
            self.pages.len(),
            usize::try_from(self.max_pages).unwrap_or(0)
        );
        self.max_pages
    }

    /// Matches cached pages starting from a previously registered `(start_block, start_node)`
    /// hint. Returns `(first_block_checked, matched_pages_from_first_block)`.
    /// Falls back to root `(0, 0)` if the hint is not live.
    pub fn match_prefix_from(
        &self,
        tokens: &[u32],
        pages: &[PageId],
        start_block: usize,
        start_node: u32,
    ) -> (usize, Vec<PageId>) {
        assert!(!self.nodes.is_empty());
        assert!(self.nodes[0].alive);
        let full_blocks = tokens.len() / PAGE_BLOCK_LEN;
        let valid_hint = start_block > 0
            && start_block <= full_blocks
            && start_block <= pages.len()
            && usize::try_from(start_node)
                .ok()
                .and_then(|idx| self.nodes.get(idx))
                .is_some_and(|node| node.alive && node.page_id == Some(pages[start_block - 1]));
        let (mut node_id, first_block) = if valid_hint {
            (start_node, start_block)
        } else {
            (0_u32, 0_usize)
        };
        let mut matched_pages = Vec::new();
        let token_start = first_block.saturating_mul(PAGE_BLOCK_LEN);
        for chunk in tokens[token_start..].chunks_exact(PAGE_BLOCK_LEN) {
            let block_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, chunk);
            let Some(next_node_id) = self.find_matching_child(node_id, block_hash, chunk) else {
                break;
            };
            let Ok(next_idx) = usize::try_from(next_node_id) else {
                break;
            };
            let Some(page_id) = self.nodes[next_idx].page_id else {
                break;
            };
            matched_pages.push(page_id);
            node_id = next_node_id;
        }
        (first_block, matched_pages)
    }

    pub fn match_prefix(&self, tokens: &[u32]) -> MatchedPrefix {
        assert!(!self.nodes.is_empty());
        assert!(self.nodes[0].alive);
        let mut node_id: u32 = 0;
        let mut page_ids = Vec::new();
        for chunk in tokens.chunks_exact(PAGE_BLOCK_LEN) {
            let block_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, chunk);
            let Some(next_node_id) = self.find_matching_child(node_id, block_hash, chunk) else {
                break;
            };
            let Ok(next_idx) = usize::try_from(next_node_id) else {
                break;
            };
            let Some(page_id) = self.nodes[next_idx].page_id else {
                break;
            };
            page_ids.push(page_id);
            node_id = next_node_id;
        }
        let matched_blocks = u32::try_from(page_ids.len()).unwrap_or(u32::MAX);
        let matched_tokens = matched_blocks.saturating_mul(KV_PAGE_TOKENS);
        assert!(usize::try_from(matched_tokens).unwrap_or(usize::MAX) <= tokens.len());
        MatchedPrefix {
            page_ids,
            matched_tokens,
            node_id,
        }
    }

    pub fn verify_prefix_pages(&self, tokens: &[u32], page_ids: &[PageId]) -> bool {
        assert!(!self.nodes.is_empty());
        let mut valid = true;
        for (block_idx, page_id) in page_ids.iter().enumerate() {
            let start = block_idx.saturating_mul(PAGE_BLOCK_LEN);
            let end = start.saturating_add(PAGE_BLOCK_LEN);
            if end > tokens.len() {
                valid = false;
                break;
            }
            let Some(stored) = self.page_tokens(*page_id) else {
                valid = false;
                break;
            };
            if stored.as_slice() != &tokens[start..end] {
                valid = false;
                break;
            }
        }
        assert!(self.nodes[0].alive);
        valid
    }

    pub fn page_tokens(&self, id: PageId) -> Option<&[u32; PAGE_BLOCK_LEN]> {
        assert!(self.max_pages > 0);
        let idx = self.page_index(id).ok()?;
        let node_id = self.pages[idx].radix_node?;
        let node_idx = usize::try_from(node_id).ok()?;
        let node = self.nodes.get(node_idx)?;
        assert!(node.alive);
        Some(&node.block_tokens)
    }

    pub fn free_pages(&self) -> u32 {
        assert!(self.max_pages > 0);
        u32::try_from(self.free_stack.len()).unwrap_or(u32::MAX)
    }

    pub fn resident_pages(&self) -> u32 {
        assert!(self.allocated_pages <= self.max_pages);
        self.allocated_pages
    }

    /// True when the page holds a cached prefix that no lane references.
    pub fn is_unreferenced(&self, id: PageId) -> bool {
        self.page_index(id)
            .is_ok_and(|idx| self.pages[idx].allocated && self.pages[idx].refcount == 0)
    }

    pub fn allocate_page(&mut self, now_ms: u64) -> Result<PageId, CoreError> {
        assert!(self.max_pages > 0);
        if self.free_stack.is_empty() {
            let _ = self.evict_lru(1);
        }
        let Some(page_id) = self.free_stack.pop() else {
            return Err(CoreError::OutOfMemory);
        };
        let idx = self.page_index(page_id)?;
        assert!(!self.pages[idx].allocated);
        self.pages[idx] = PageEntry {
            allocated: true,
            refcount: 1,
            token_hash: 0,
            lru_tick: now_ms,
            radix_node: None,
        };
        self.allocated_pages = self.allocated_pages.saturating_add(1);
        assert_eq!(self.pages[idx].refcount, 1);
        Ok(page_id)
    }

    pub fn retain_page(&mut self, id: PageId) -> Result<(), CoreError> {
        let idx = self.page_index(id)?;
        if !self.pages[idx].allocated {
            return Err(CoreError::InvalidPage);
        }
        if self.canary.drop_refcount {
            assert!(self.canary.drop_refcount);
            return Ok(());
        }
        let before = self.pages[idx].refcount;
        let Some(next) = before.checked_add(1) else {
            return Err(CoreError::InvalidState);
        };
        self.pages[idx].refcount = next;
        assert_eq!(self.pages[idx].refcount, before + 1);
        assert!(self.pages[idx].allocated);
        Ok(())
    }

    pub fn release_page(&mut self, id: PageId, now_ms: u64) -> Result<(), CoreError> {
        let idx = self.page_index(id)?;
        if !self.pages[idx].allocated {
            return Err(CoreError::InvalidPage);
        }
        if self.pages[idx].refcount == 0 {
            if self.canary.drop_refcount {
                assert!(self.canary.drop_refcount);
                return Ok(());
            }
            return Err(CoreError::InvalidState);
        }
        let decrement: u32 = if self.canary.drop_refcount && self.pages[idx].refcount >= 2 {
            2
        } else {
            1
        };
        self.pages[idx].refcount = self.pages[idx].refcount.saturating_sub(decrement);
        self.pages[idx].lru_tick = now_ms;
        if self.pages[idx].refcount == 0 && self.pages[idx].radix_node.is_none() {
            self.pages[idx].allocated = false;
            self.pages[idx].token_hash = 0;
            self.allocated_pages = self.allocated_pages.saturating_sub(1);
            if !self.canary.leak_kv_page {
                self.free_stack.push(id);
            }
        }
        assert_eq!(self.pages[idx].lru_tick, now_ms);
        assert!(idx < self.pages.len());
        Ok(())
    }

    pub fn register_prefix(
        &mut self,
        tokens: &[u32],
        pages: &[PageId],
        now_ms: u64,
    ) -> Result<u32, CoreError> {
        let (node_id, _) = self.register_prefix_from(tokens, pages, 0, 0, now_ms)?;
        Ok(node_id)
    }

    /// Continues prefix registration from a previously registered `(start_block, start_node)`
    /// hint. Falls back to root if the hint is stale, and returns `(deepest_node, blocks_matched)`.
    pub fn register_prefix_from(
        &mut self,
        tokens: &[u32],
        pages: &[PageId],
        start_block: usize,
        start_node: u32,
        now_ms: u64,
    ) -> Result<(u32, usize), CoreError> {
        let full_blocks = tokens.len() / PAGE_BLOCK_LEN;
        if pages.len() < full_blocks {
            return Err(CoreError::InvalidPage);
        }
        let valid_hint = start_block > 0
            && start_block <= full_blocks
            && usize::try_from(start_node)
                .ok()
                .and_then(|idx| self.nodes.get(idx))
                .is_some_and(|node| node.alive && node.page_id == Some(pages[start_block - 1]));
        let (mut node_id, first_block) = if valid_hint {
            (start_node, start_block)
        } else {
            (0_u32, 0_usize)
        };
        let mut registered_blocks = first_block;
        let token_start = first_block.saturating_mul(PAGE_BLOCK_LEN);
        for (offset, chunk) in tokens[token_start..]
            .chunks_exact(PAGE_BLOCK_LEN)
            .enumerate()
        {
            let block_idx = first_block.saturating_add(offset);
            let page_id = pages[block_idx];
            let page_idx = self.page_index(page_id)?;
            if !self.pages[page_idx].allocated {
                return Err(CoreError::InvalidPage);
            }
            let block_hash = fnv1a_u32_slice(FNV1A_OFFSET_BASIS, chunk);
            if let Some(existing_id) = self.find_exact_child(node_id, block_hash, chunk) {
                let Ok(existing_idx) = usize::try_from(existing_id) else {
                    break;
                };
                if self.nodes[existing_idx].page_id != Some(page_id) {
                    break;
                }
                self.touch_node_page(existing_id, now_ms);
                node_id = existing_id;
                registered_blocks = block_idx.saturating_add(1);
                continue;
            }
            if self.pages[page_idx].radix_node.is_some() {
                break;
            }
            let new_node_id = self.attach_new_node(node_id, page_id, block_hash, chunk, now_ms)?;
            node_id = new_node_id;
            registered_blocks = block_idx.saturating_add(1);
        }
        assert!(usize::try_from(node_id).unwrap_or(usize::MAX) < self.nodes.len());
        assert!(self.nodes[0].alive);
        Ok((node_id, registered_blocks))
    }

    pub fn evict_lru(&mut self, needed: u32) -> u32 {
        self.evict_lru_where(needed, |_| true)
    }

    /// Evicts up to `needed` unreferenced leaf pages among those `evictable` accepts.
    pub fn evict_lru_where(&mut self, needed: u32, evictable: impl Fn(PageId) -> bool) -> u32 {
        assert!(!self.nodes.is_empty());
        let mut evicted: u32 = 0;
        while evicted < needed {
            let Some(victim_node_id) = self.select_lru_leaf_node(&evictable) else {
                break;
            };
            self.evict_leaf_node(victim_node_id);
            evicted += 1;
        }
        assert!(evicted <= needed);
        evicted
    }

    pub fn stats(&self) -> KvPoolStats {
        let mut pinned_pages: u32 = 0;
        let mut cached_pages: u32 = 0;
        let mut refcount_sum: u64 = 0;
        for page in &self.pages {
            if page.allocated {
                if page.refcount > 0 {
                    pinned_pages += 1;
                    refcount_sum = refcount_sum.saturating_add(u64::from(page.refcount));
                } else {
                    cached_pages += 1;
                }
            }
        }
        let mut radix_nodes: u32 = 0;
        for node in self.nodes.iter().skip(1) {
            if node.alive {
                radix_nodes += 1;
            }
        }
        let free_pages = u32::try_from(self.free_stack.len()).unwrap_or(u32::MAX);
        assert!(self.max_pages > 0);
        assert_eq!(self.allocated_pages, pinned_pages + cached_pages);
        if !self.canary.leak_kv_page {
            assert_eq!(free_pages + pinned_pages + cached_pages, self.max_pages);
        }
        KvPoolStats {
            free_pages,
            pinned_pages,
            cached_pages,
            total_pages: self.max_pages,
            refcount_sum,
            radix_nodes,
        }
    }

    fn page_index(&self, id: PageId) -> Result<usize, CoreError> {
        assert!(self.max_pages > 0);
        if id.0 >= self.max_pages {
            return Err(CoreError::InvalidPage);
        }
        let Ok(idx) = usize::try_from(id.0) else {
            return Err(CoreError::InvalidPage);
        };
        assert!(idx < self.pages.len());
        Ok(idx)
    }

    fn find_matching_child(&self, parent_id: u32, block_hash: u64, chunk: &[u32]) -> Option<u32> {
        assert_eq!(chunk.len(), PAGE_BLOCK_LEN);
        if let Some(exact) = self.find_exact_child(parent_id, block_hash, chunk) {
            return Some(exact);
        }
        if !self.canary.corrupt_prefix_match {
            return None;
        }
        let parent_idx = usize::try_from(parent_id).ok()?;
        let parent = self.nodes.get(parent_idx)?;
        assert!(parent.alive);
        for bucket in parent.children.values() {
            for candidate in bucket {
                let cand_idx = usize::try_from(*candidate).ok()?;
                if self.nodes[cand_idx].alive {
                    return Some(*candidate);
                }
            }
        }
        None
    }

    fn find_exact_child(&self, parent_id: u32, block_hash: u64, chunk: &[u32]) -> Option<u32> {
        assert_eq!(chunk.len(), PAGE_BLOCK_LEN);
        let parent_idx = usize::try_from(parent_id).ok()?;
        let parent = self.nodes.get(parent_idx)?;
        assert!(parent.alive);
        let bucket = parent.children.get(&block_hash)?;
        for candidate in bucket {
            let cand_idx = usize::try_from(*candidate).ok()?;
            let child = &self.nodes[cand_idx];
            if child.alive && child.block_tokens.as_slice() == chunk {
                return Some(*candidate);
            }
        }
        None
    }

    fn touch_node_page(&mut self, node_id: u32, now_ms: u64) {
        let Ok(node_idx) = usize::try_from(node_id) else {
            return;
        };
        assert!(node_idx < self.nodes.len());
        if let Some(page_id) = self.nodes[node_idx].page_id
            && let Ok(page_idx) = self.page_index(page_id)
        {
            self.pages[page_idx].lru_tick = now_ms;
            assert_eq!(self.pages[page_idx].lru_tick, now_ms);
        }
    }

    fn attach_new_node(
        &mut self,
        parent_id: u32,
        page_id: PageId,
        block_hash: u64,
        chunk: &[u32],
        now_ms: u64,
    ) -> Result<u32, CoreError> {
        assert_eq!(chunk.len(), PAGE_BLOCK_LEN);
        let mut block_tokens = [0u32; PAGE_BLOCK_LEN];
        block_tokens.copy_from_slice(chunk);
        let new_node = RadixNode {
            parent: Some(parent_id),
            block_hash,
            block_tokens,
            page_id: Some(page_id),
            children: BTreeMap::new(),
            alive: true,
        };
        let node_id = if let Some(reused) = self.free_nodes.pop() {
            let Ok(reused_idx) = usize::try_from(reused) else {
                return Err(CoreError::InvalidState);
            };
            self.nodes[reused_idx] = new_node;
            reused
        } else {
            let Ok(next_id) = u32::try_from(self.nodes.len()) else {
                return Err(CoreError::OutOfMemory);
            };
            self.nodes.push(new_node);
            next_id
        };
        let Ok(parent_idx) = usize::try_from(parent_id) else {
            return Err(CoreError::InvalidState);
        };
        self.nodes[parent_idx]
            .children
            .entry(block_hash)
            .or_default()
            .push(node_id);
        let page_idx = self.page_index(page_id)?;
        self.pages[page_idx].token_hash = block_hash;
        self.pages[page_idx].radix_node = Some(node_id);
        self.pages[page_idx].lru_tick = now_ms;
        assert_eq!(self.pages[page_idx].radix_node, Some(node_id));
        Ok(node_id)
    }

    fn select_lru_leaf_node(&self, evictable: &impl Fn(PageId) -> bool) -> Option<u32> {
        assert!(!self.nodes.is_empty());
        let mut best: Option<(u64, u32, u32)> = None;
        for (idx, node) in self.nodes.iter().enumerate().skip(1) {
            if !node.alive || !node.children.is_empty() {
                continue;
            }
            let Some(page_id) = node.page_id else {
                continue;
            };
            let Ok(page_idx) = self.page_index(page_id) else {
                continue;
            };
            let page = self.pages[page_idx];
            if !page.allocated || page.refcount > 0 || !evictable(page_id) {
                continue;
            }
            let Ok(node_id) = u32::try_from(idx) else {
                continue;
            };
            let key = (page.lru_tick, page_id.0, node_id);
            let is_better = match best {
                None => true,
                Some(prev) => key < prev,
            };
            if is_better {
                best = Some(key);
            }
        }
        assert!(self.nodes[0].alive);
        best.map(|(_, _, node_id)| node_id)
    }

    fn evict_leaf_node(&mut self, node_id: u32) {
        let Ok(node_idx) = usize::try_from(node_id) else {
            return;
        };
        assert!(node_idx > 0);
        assert!(self.nodes[node_idx].alive);
        let parent_id = self.nodes[node_idx].parent;
        let block_hash = self.nodes[node_idx].block_hash;
        let page_id = self.nodes[node_idx].page_id;
        if let Some(pid) = parent_id
            && let Ok(parent_idx) = usize::try_from(pid)
            && let Some(bucket) = self.nodes[parent_idx].children.get_mut(&block_hash)
        {
            bucket.retain(|child| *child != node_id);
            if bucket.is_empty() {
                self.nodes[parent_idx].children.remove(&block_hash);
            }
        }
        self.nodes[node_idx].alive = false;
        self.nodes[node_idx].parent = None;
        self.nodes[node_idx].page_id = None;
        self.nodes[node_idx].children.clear();
        self.free_nodes.push(node_id);
        if let Some(pid) = page_id
            && let Ok(page_idx) = self.page_index(pid)
        {
            if self.pages[page_idx].allocated {
                self.allocated_pages = self.allocated_pages.saturating_sub(1);
            }
            self.pages[page_idx].allocated = false;
            self.pages[page_idx].refcount = 0;
            self.pages[page_idx].token_hash = 0;
            self.pages[page_idx].radix_node = None;
            self.free_stack.push(pid);
        }
    }
}
