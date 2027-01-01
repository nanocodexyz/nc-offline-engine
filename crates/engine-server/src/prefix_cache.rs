//! Prompt prefixes on disk: KV pages and recurrent state in files the HAL writes and reads.
use std::fs::{self, File, Permissions};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use engine_core::disk_index::{DiskIndex, DiskPrefix};
use engine_core::scheduler::{MIN_SSD_PREFIX_TOKENS, Scheduler};
use engine_core::types::{KV_PAGE_TOKENS, PageId, SlotId};

use crate::hal_ffi::HalHandle;

const EXTENSION: &str = "q4kv";
/// A file still being written after this long belongs to a server that is gone.
const STALE_WRITE: Duration = Duration::from_secs(600);

pub(crate) struct PrefixCache {
    dir: PathBuf,
    model_tag: String,
    index: DiskIndex,
    pub(crate) max_bytes: u64,
    /// A KV page the scheduler never hands out. Takes what a file holds and memory still has, so a
    /// load never writes to pages other requests are reading.
    spare_page: u32,
}

impl PrefixCache {
    /// Opens the directory and lists what it has for this model. None when it cannot be used.
    pub(crate) fn open(
        dir: &Path,
        model_tag: String,
        max_bytes: u64,
        spare_page: u32,
    ) -> Option<Self> {
        fs::create_dir_all(dir).ok()?;
        let mut index = DiskIndex::default();
        for entry in fs::read_dir(dir).ok()?.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if let Some(file) = parse_name(name, &model_tag) {
                index.insert(file);
            } else if name.ends_with(".q4kv.tmp") && age(&entry) > STALE_WRITE {
                let _ = fs::remove_file(entry.path());
            }
        }
        Some(Self {
            dir: dir.to_path_buf(),
            model_tag,
            index,
            max_bytes,
            spare_page,
        })
    }

    /// Saves the state after `prefix`, leaving out the pages other files already hold. Skips it when
    /// that would keep fewer than `min_new_tokens`.
    pub(crate) fn store(
        &mut self,
        hal: &HalHandle,
        prefix: &[u32],
        slot: SlotId,
        kv_pages: &[PageId],
        min_new_tokens: u32,
    ) -> bool {
        let Some(file) = self.index.plan_save(prefix, min_new_tokens) else {
            return false;
        };
        let path = self.path(file);
        let pages: Vec<u32> = kv_pages[index(file.base)..].iter().map(|p| p.0).collect();
        if hal.save_prefix_cache(slot.0, &pages, &path).is_err() {
            return false;
        }
        let _ = fs::set_permissions(&path, Permissions::from_mode(0o600));
        self.index.insert(file);
        let mut upto = prefix.to_vec();
        upto.push(0);
        self.touch(&self.index.longest_chain(&upto));
        self.delete_excess();
        true
    }

    /// Loads the longest prefix of this prompt, when memory has clearly less of it. Returns how many
    /// tokens it restored.
    pub(crate) fn load(
        &mut self,
        hal: &HalHandle,
        scheduler: &mut Scheduler,
        prompt: &[u32],
        now_ms: u64,
    ) -> u32 {
        loop {
            let chain = self.index.longest_chain(prompt);
            let Some(last) = chain.last().copied() else {
                return 0;
            };
            let cached = scheduler.find_ram_prefix_match_len(prompt);
            if last.pages * KV_PAGE_TOKENS < cached.saturating_add(MIN_SSD_PREFIX_TOKENS) {
                return 0;
            }
            let prefix = &prompt[..last.token_len()];
            let resident = scheduler.resident_prefix_len(prefix) / KV_PAGE_TOKENS;
            let Some((slot, pages)) = scheduler.prepare_ssd_prefix_hydrate(prefix, now_ms) else {
                return 0;
            };
            // Each file also carries state, so the last one has to be read in any case.
            let bad = chain
                .iter()
                .filter(|file| file.pages > resident || **file == last)
                .find(|file| {
                    let targets: Vec<u32> = (file.base..file.pages)
                        .map(|page| {
                            if page < resident {
                                self.spare_page
                            } else {
                                pages[index(page)].0
                            }
                        })
                        .collect();
                    hal.load_prefix_cache(slot.0, &targets, &self.path(**file))
                        .is_err()
                });
            let Some(bad) = bad else {
                scheduler.commit_ssd_prefix_hydrate(prefix, slot, &pages, now_ms);
                self.touch(&chain);
                return last.pages * KV_PAGE_TOKENS;
            };
            scheduler.abort_ssd_prefix_hydrate(slot, &pages);
            self.index.remove(*bad);
            let _ = fs::remove_file(self.path(*bad));
        }
    }

    fn path(&self, file: DiskPrefix) -> PathBuf {
        let DiskPrefix { pages, hash, base } = file;
        let tag = &self.model_tag;
        self.dir.join(if base == 0 {
            format!("{tag}_{hash:016x}_{pages}.{EXTENSION}")
        } else {
            format!("{tag}_{hash:016x}_{pages}_{base}.{EXTENSION}")
        })
    }

    /// Marks files as used together, each later than the ones that build on it.
    fn touch(&self, chain: &[DiskPrefix]) {
        for file in chain.iter().rev() {
            if let Ok(handle) = File::options().write(true).open(self.path(*file)) {
                let _ = handle.set_modified(SystemTime::now());
            }
        }
    }

    /// Deletes the files used least recently, of any model, until the rest fit.
    fn delete_excess(&mut self) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(SystemTime, PathBuf, u64)> = entries
            .flatten()
            .filter(|entry| entry.path().extension().is_some_and(|e| e == EXTENSION))
            .filter_map(|entry| {
                let meta = entry.metadata().ok()?;
                let used = meta.modified().unwrap_or(UNIX_EPOCH);
                Some((used, entry.path(), meta.len()))
            })
            .collect();
        files.sort();
        let mut total: u64 = files.iter().map(|(_, _, bytes)| bytes).sum();
        for (_, path, bytes) in files {
            if total <= self.max_bytes {
                return;
            }
            let _ = fs::remove_file(&path);
            total = total.saturating_sub(bytes);
            let name = path.file_name().and_then(|name| name.to_str());
            if let Some(file) = name.and_then(|name| parse_name(name, &self.model_tag)) {
                self.index.remove(file);
            }
        }
    }
}

fn index(raw: u32) -> usize {
    usize::try_from(raw).unwrap_or(usize::MAX)
}

fn age(entry: &fs::DirEntry) -> Duration {
    let modified = entry.metadata().and_then(|meta| meta.modified());
    modified
        .ok()
        .and_then(|at| at.elapsed().ok())
        .unwrap_or_default()
}

fn parse_name(name: &str, model_tag: &str) -> Option<DiskPrefix> {
    let stem = name.strip_suffix(EXTENSION)?.strip_suffix('.')?;
    let rest = stem.strip_prefix(model_tag)?.strip_prefix('_')?;
    let (hash, pages) = rest.split_once('_')?;
    let (pages, base) = pages.split_once('_').unwrap_or((pages, "0"));
    let file = DiskPrefix {
        pages: pages.parse().ok()?,
        hash: u64::from_str_radix(hash, 16).ok()?,
        base: base.parse().ok()?,
    };
    (file.base < file.pages && file.pages >= MIN_SSD_PREFIX_TOKENS / KV_PAGE_TOKENS).then_some(file)
}

#[cfg(test)]
mod tests {
    use super::{DiskPrefix, parse_name};

    #[test]
    fn file_names_say_which_pages_they_hold() {
        let file = |pages, base| {
            Some(DiskPrefix {
                pages,
                hash: 0xab,
                base,
            })
        };
        assert_eq!(
            parse_name("m-df0_00000000000000ab_40.q4kv", "m-df0"),
            file(40, 0)
        );
        assert_eq!(
            parse_name("m-df0_00000000000000ab_40_12.q4kv", "m-df0"),
            file(40, 12)
        );
        for other in [
            "m-df0_00000000000000ab_40_40.q4kv",
            "m-df0_00000000000000ab_4.q4kv",
            "m-df0_00000000000000ab_40.q4kv.tmp",
            "m-df0-l2_00000000000000ab_40.q4kv",
            "m-df0_xyz_40.q4kv",
        ] {
            assert_eq!(parse_name(other, "m-df0"), None, "{other}");
        }
    }
}
