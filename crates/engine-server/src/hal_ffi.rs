use std::ffi::{CStr, CString, c_char, c_int};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) const Q4_MAX_BATCH_LANES: usize = 8;
pub(crate) const Q4_MAX_SPEC_TOKENS: usize = 64;
pub(crate) const Q4_DFLASH_BLOCK_SIZE: u32 = 8;

const ERR_BUF_CAP: usize = 512;
const SIGINT_NUM: c_int = 2;
const SIGTERM_NUM: c_int = 15;
const POLLIN: i16 = 0x0001;

#[cfg(target_os = "macos")]
type PollNfds = u32;
#[cfg(not(target_os = "macos"))]
type PollNfds = usize;

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

type Q4Status = c_int;
const Q4_OK: Q4Status = 0;

fn status_label(status: Q4Status) -> &'static str {
    match status {
        0 => "Q4_OK",
        1 => "Q4_ERR_ARG",
        2 => "Q4_ERR_IO",
        3 => "Q4_ERR_OOM",
        4 => "Q4_ERR_METAL",
        5 => "Q4_ERR_ANE",
        6 => "Q4_ERR_STATE",
        _ => "Q4_ERR_UNKNOWN",
    }
}

#[repr(C)]
struct Q4HalConfig {
    pub gguf_shard1_path: *const c_char,
    pub gguf_shard2_path: *const c_char,
    pub draft_dir_path: *const c_char,
    pub metallib_path: *const c_char,
    pub max_kv_pages: u32,
    pub max_state_slots: u32,
    pub enable_ane: u32,
    pub ane_min_tokens: u32,
    pub enable_dflash: u32,
    pub enable_fp16_ane: u32,
    pub metal_budget_bytes: u64,
    pub expert_memory_bytes: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Q4ModelInfo {
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub num_qsa_layers: u32,
    pub num_gdn_layers: u32,
    pub max_context: u32,
    pub max_kv_pages: u32,
    pub max_state_slots: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub ane_ready: u32,
    pub dflash_ready: u32,
    pub weights_bytes: u64,
    pub kv_pool_bytes: u64,
    pub state_pool_bytes: u64,
    pub ane_weights_bytes: u64,
    pub total_metal_bytes: u64,
}

#[repr(C)]
struct Q4PrefillReq {
    pub slot_id: u32,
    pub start_pos: u32,
    pub n_tokens: u32,
    pub tokens: *const u32,
    pub n_kv_pages: u32,
    pub kv_pages: *const u32,
    pub use_ane: u32,
    pub want_logits: u32,
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub rng_seed: u64,
    pub next_tokens: *const u32,
    pub next_n_tokens: u32,
    pub checkpoint_slot_id: u32,
    pub checkpoint_offset: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Q4PrefillOut {
    pub next_token: u32,
    pub ane_used: u32,
    pub ane_faulted: u32,
    pub gpu_us: u64,
    pub ane_us: u64,
    pub top_logit: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Q4DecodeLane {
    pub slot_id: u32,
    pub pos: u32,
    pub n_tokens: u32,
    pub tokens: [u32; Q4_MAX_SPEC_TOKENS],
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub n_kv_pages: u32,
    pub kv_pages: *const u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub rng_seed: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Q4DecodeLaneOut {
    pub accepted_count: u32,
    pub emitted_count: u32,
    pub emitted_tokens: [u32; Q4_MAX_SPEC_TOKENS],
    pub top_logit: f32,
}

impl Default for Q4DecodeLaneOut {
    fn default() -> Self {
        Self {
            accepted_count: 0,
            emitted_count: 0,
            emitted_tokens: [0; Q4_MAX_SPEC_TOKENS],
            top_logit: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Q4DecodeOut {
    pub n_lanes: u32,
    pub lanes: [Q4DecodeLaneOut; Q4_MAX_BATCH_LANES],
    pub gpu_us: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Q4HalStats {
    pub metal_allocated_bytes: u64,
    pub metal_recommended_bytes: u64,
    pub ane_calls: u64,
    pub ane_faults: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub dflash_drafts_total: u64,
    pub dflash_accepted_total: u64,
    pub weights_loaded: u32,
    pub ane_loaded: u32,
    pub weights_mapped_bytes: u64,
    pub weights_resident_bytes: u64,
    pub residency_held: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Q4Residency {
    pub paged_in_bytes: u64,
    pub elapsed_us: u64,
}

#[repr(C)]
struct Q4HalOpaque {
    _private: [u8; 0],
}

#[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
unsafe extern "C" {
    fn q4_hal_create(
        cfg: *const Q4HalConfig,
        out: *mut *mut Q4HalOpaque,
        info: *mut Q4ModelInfo,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_destroy(hal: *mut Q4HalOpaque);
    fn q4_hal_release_weights(
        hal: *mut Q4HalOpaque,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_restore_weights(
        hal: *mut Q4HalOpaque,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_acquire_residency(
        hal: *mut Q4HalOpaque,
        out: *mut Q4Residency,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_keep_residency(hal: *mut Q4HalOpaque, held: *mut u32) -> Q4Status;
    fn q4_hal_drop_residency(hal: *mut Q4HalOpaque) -> Q4Status;
    fn q4_hal_reset_slot(hal: *mut Q4HalOpaque, slot_id: u32) -> Q4Status;
    fn q4_hal_copy_slot(hal: *mut Q4HalOpaque, src_slot: u32, dst_slot: u32) -> Q4Status;
    fn q4_hal_prefill(
        hal: *mut Q4HalOpaque,
        req: *const Q4PrefillReq,
        out: *mut Q4PrefillOut,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_decode_batch(
        hal: *mut Q4HalOpaque,
        lanes: *const Q4DecodeLane,
        n_lanes: u32,
        out: *mut Q4DecodeOut,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_dflash_draft(
        hal: *mut Q4HalOpaque,
        slot_id: u32,
        last_token: u32,
        pos: u32,
        block_size: u32,
        draft_out: *mut u32,
        n_draft_out: *mut u32,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_stats(hal: *const Q4HalOpaque, out: *mut Q4HalStats) -> Q4Status;
    fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
    fn poll(fds: *mut PollFd, nfds: PollNfds, timeout: c_int) -> c_int;
}

#[cfg(not(stub_hal))]
#[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
unsafe extern "C" {
    fn q4_hal_save_prefix_cache(
        hal: *mut Q4HalOpaque,
        slot_id: u32,
        kv_pages: *const u32,
        n_kv_pages: u32,
        file_path: *const c_char,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
    fn q4_hal_load_prefix_cache(
        hal: *mut Q4HalOpaque,
        slot_id: u32,
        kv_pages: *const u32,
        n_kv_pages: u32,
        file_path: *const c_char,
        err_buf: *mut c_char,
        err_cap: u32,
    ) -> Q4Status;
}

extern "C" fn handle_shutdown_signal(_sig: c_int) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

pub(crate) fn install_signal_handlers() {
    #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
    unsafe {
        let _ = signal(SIGINT_NUM, handle_shutdown_signal);
        let _ = signal(SIGTERM_NUM, handle_shutdown_signal);
    }
}

pub(crate) fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::Relaxed)
}

/// Waits up to `timeout_ms` for `fd` to become readable or report hangup/error.
pub(crate) fn poll_readable(fd: c_int, timeout_ms: c_int) -> bool {
    let mut pfd = PollFd {
        fd,
        events: POLLIN,
        revents: 0,
    };
    #[expect(
        unsafe_code,
        reason = "POSIX poll for immediate socket wake and zero-wait disconnect probe"
    )]
    let ret = unsafe { poll(&raw mut pfd, 1, timeout_ms) };
    ret > 0 && pfd.revents != 0
}

pub(crate) struct HalInitConfig {
    pub gguf_shard1_path: String,
    pub gguf_shard2_path: Option<String>,
    pub draft_dir_path: Option<String>,
    pub metallib_path: String,
    pub max_kv_pages: u32,
    pub max_state_slots: u32,
    pub enable_ane: bool,
    pub ane_min_tokens: u32,
    pub enable_dflash: bool,
    pub enable_fp16_ane: bool,
    pub metal_budget_bytes: u64,
    pub expert_memory_bytes: u64,
}

pub(crate) struct PrefillArgs<'a> {
    pub slot_id: u32,
    pub start_pos: u32,
    pub tokens: &'a [u32],
    pub kv_pages: &'a [u32],
    pub use_ane: bool,
    pub want_logits: bool,
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub rng_seed: u64,
    pub next_tokens: &'a [u32],
    pub checkpoint_slot_id: u32,
    pub checkpoint_offset: u32,
}

pub(crate) struct DecodeLaneArgs<'a> {
    pub slot_id: u32,
    pub pos: u32,
    pub tokens: &'a [u32],
    pub prev_token_1: u32,
    pub prev_token_2: u32,
    pub kv_pages: &'a [u32],
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub rng_seed: u64,
}

pub(crate) struct HalHandle {
    ptr: *mut Q4HalOpaque,
    info: Q4ModelInfo,
}

impl HalHandle {
    pub(crate) fn create(cfg: &HalInitConfig) -> Result<Self, String> {
        let shard1 = to_cstring(&cfg.gguf_shard1_path, "gguf_shard1_path")?;
        let shard2 = to_opt_cstring(cfg.gguf_shard2_path.as_deref(), "gguf_shard2_path")?;
        let draft = to_opt_cstring(cfg.draft_dir_path.as_deref(), "draft_dir_path")?;
        let metallib = to_cstring(&cfg.metallib_path, "metallib_path")?;

        let c_cfg = Q4HalConfig {
            gguf_shard1_path: shard1.as_ptr(),
            gguf_shard2_path: shard2.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            draft_dir_path: draft.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            metallib_path: metallib.as_ptr(),
            max_kv_pages: cfg.max_kv_pages,
            max_state_slots: cfg.max_state_slots,
            enable_ane: u32::from(cfg.enable_ane),
            ane_min_tokens: cfg.ane_min_tokens,
            enable_dflash: u32::from(cfg.enable_dflash),
            enable_fp16_ane: u32::from(cfg.enable_fp16_ane),
            metal_budget_bytes: cfg.metal_budget_bytes,
            expert_memory_bytes: cfg.expert_memory_bytes,
        };
        let mut raw: *mut Q4HalOpaque = ptr::null_mut();
        let mut info = Q4ModelInfo::default();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);

        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_create(
                &raw const c_cfg,
                &raw mut raw,
                &raw mut info,
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK || raw.is_null() {
            return Err(format_hal_err("q4_hal_create", status, &err_buf));
        }
        Ok(Self { ptr: raw, info })
    }

    pub(crate) fn info(&self) -> Q4ModelInfo {
        assert!(!self.ptr.is_null());
        self.info
    }

    pub(crate) fn release_weights(&mut self) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_release_weights(self.ptr, err_buf.as_mut_ptr(), cap) };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_release_weights", status, &err_buf));
        }
        Ok(())
    }

    pub(crate) fn restore_weights(&mut self) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_restore_weights(self.ptr, err_buf.as_mut_ptr(), cap) };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_restore_weights", status, &err_buf));
        }
        Ok(())
    }

    pub(crate) fn acquire_residency(&mut self) -> Result<Q4Residency, String> {
        assert!(!self.ptr.is_null());
        let mut out = Q4Residency::default();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status =
            unsafe { q4_hal_acquire_residency(self.ptr, &raw mut out, err_buf.as_mut_ptr(), cap) };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_acquire_residency", status, &err_buf));
        }
        Ok(out)
    }

    /// Returns whether the hold is still in place.
    pub(crate) fn keep_residency(&mut self) -> bool {
        assert!(!self.ptr.is_null());
        let mut held: u32 = 0;
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_keep_residency(self.ptr, &raw mut held) };
        status == Q4_OK && held != 0
    }

    pub(crate) fn drop_residency(&mut self) {
        assert!(!self.ptr.is_null());
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let _ = unsafe { q4_hal_drop_residency(self.ptr) };
    }

    pub(crate) fn reset_slot(&mut self, slot_id: u32) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_reset_slot(self.ptr, slot_id) };
        if status != Q4_OK {
            return Err(format!(
                "q4_hal_reset_slot failed: {}",
                status_label(status)
            ));
        }
        Ok(())
    }

    pub(crate) fn copy_slot(&mut self, src_slot: u32, dst_slot: u32) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_copy_slot(self.ptr, src_slot, dst_slot) };
        if status != Q4_OK {
            return Err(format!("q4_hal_copy_slot failed: {}", status_label(status)));
        }
        Ok(())
    }

    pub(crate) fn prefill(&mut self, args: &PrefillArgs<'_>) -> Result<Q4PrefillOut, String> {
        assert!(!self.ptr.is_null());
        let n_tokens = u32::try_from(args.tokens.len())
            .map_err(|_| "prefill token count exceeds u32".to_owned())?;
        let n_kv_pages = u32::try_from(args.kv_pages.len())
            .map_err(|_| "prefill kv page count exceeds u32".to_owned())?;
        let c_req = Q4PrefillReq {
            slot_id: args.slot_id,
            start_pos: args.start_pos,
            n_tokens,
            tokens: args.tokens.as_ptr(),
            n_kv_pages,
            kv_pages: args.kv_pages.as_ptr(),
            use_ane: u32::from(args.use_ane),
            want_logits: u32::from(args.want_logits),
            prev_token_1: args.prev_token_1,
            prev_token_2: args.prev_token_2,
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            rng_seed: args.rng_seed,
            next_tokens: if args.next_tokens.is_empty() {
                ptr::null()
            } else {
                args.next_tokens.as_ptr()
            },
            next_n_tokens: u32::try_from(args.next_tokens.len()).unwrap_or(0),
            checkpoint_slot_id: args.checkpoint_slot_id,
            checkpoint_offset: args.checkpoint_offset,
        };
        let mut out = Q4PrefillOut::default();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_prefill(
                self.ptr,
                &raw const c_req,
                &raw mut out,
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_prefill", status, &err_buf));
        }
        Ok(out)
    }

    pub(crate) fn decode_batch(
        &mut self,
        lanes: &[DecodeLaneArgs<'_>],
    ) -> Result<Q4DecodeOut, String> {
        assert!(!self.ptr.is_null());
        if lanes.is_empty() || lanes.len() > Q4_MAX_BATCH_LANES {
            return Err("invalid decode batch lane count".to_owned());
        }
        let mut c_lanes = Vec::with_capacity(lanes.len());
        for lane in lanes {
            c_lanes.push(build_c_decode_lane(lane)?);
        }
        let n_lanes =
            u32::try_from(c_lanes.len()).map_err(|_| "decode lane count exceeds u32".to_owned())?;
        let mut out = Q4DecodeOut::default();
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_decode_batch(
                self.ptr,
                c_lanes.as_ptr(),
                n_lanes,
                &raw mut out,
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_decode_batch", status, &err_buf));
        }
        Ok(out)
    }

    pub(crate) fn dflash_draft(
        &mut self,
        slot_id: u32,
        last_token: u32,
        pos: u32,
        block_size: u32,
    ) -> Result<Vec<u32>, String> {
        assert!(!self.ptr.is_null());
        let clamped = block_size.clamp(2, Q4_DFLASH_BLOCK_SIZE);
        let mut buf = [0u32; Q4_MAX_SPEC_TOKENS];
        let mut n_draft: u32 = 0;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_dflash_draft(
                self.ptr,
                slot_id,
                last_token,
                pos,
                clamped,
                buf.as_mut_ptr(),
                &raw mut n_draft,
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_dflash_draft", status, &err_buf));
        }
        let max_out = usize::try_from(clamped.saturating_sub(1)).unwrap_or(0);
        let count = usize::try_from(n_draft).unwrap_or(0).min(max_out);
        Ok(buf[..count].to_vec())
    }

    #[cfg(stub_hal)]
    pub(crate) fn save_prefix_cache(
        &self,
        slot_id: u32,
        kv_pages: &[u32],
        path: &Path,
    ) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let _ = (slot_id, kv_pages);
        if path.as_os_str().is_empty() {
            return Err("empty prefix cache path".to_owned());
        }
        Ok(())
    }

    #[cfg(not(stub_hal))]
    pub(crate) fn save_prefix_cache(
        &self,
        slot_id: u32,
        kv_pages: &[u32],
        path: &Path,
    ) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let path_str = path
            .to_str()
            .ok_or_else(|| "prefix cache path is not valid utf-8".to_owned())?;
        let c_path = to_cstring(path_str, "file_path")?;
        let n_kv_pages = u32::try_from(kv_pages.len())
            .map_err(|_| "prefix cache kv page count exceeds u32".to_owned())?;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_save_prefix_cache(
                self.ptr,
                slot_id,
                kv_pages.as_ptr(),
                n_kv_pages,
                c_path.as_ptr(),
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_save_prefix_cache", status, &err_buf));
        }
        Ok(())
    }

    #[cfg(stub_hal)]
    pub(crate) fn load_prefix_cache(
        &self,
        slot_id: u32,
        kv_pages: &[u32],
        path: &Path,
    ) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let _ = (slot_id, kv_pages);
        if path.as_os_str().is_empty() {
            return Err("empty prefix cache path".to_owned());
        }
        Ok(())
    }

    #[cfg(not(stub_hal))]
    pub(crate) fn load_prefix_cache(
        &self,
        slot_id: u32,
        kv_pages: &[u32],
        path: &Path,
    ) -> Result<(), String> {
        assert!(!self.ptr.is_null());
        let path_str = path
            .to_str()
            .ok_or_else(|| "prefix cache path is not valid utf-8".to_owned())?;
        let c_path = to_cstring(path_str, "file_path")?;
        let n_kv_pages = u32::try_from(kv_pages.len())
            .map_err(|_| "prefix cache kv page count exceeds u32".to_owned())?;
        let mut err_buf = [0 as c_char; ERR_BUF_CAP];
        let cap = u32::try_from(ERR_BUF_CAP).unwrap_or(512);
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe {
            q4_hal_load_prefix_cache(
                self.ptr,
                slot_id,
                kv_pages.as_ptr(),
                n_kv_pages,
                c_path.as_ptr(),
                err_buf.as_mut_ptr(),
                cap,
            )
        };
        if status != Q4_OK {
            return Err(format_hal_err("q4_hal_load_prefix_cache", status, &err_buf));
        }
        Ok(())
    }

    pub(crate) fn stats(&self) -> Result<Q4HalStats, String> {
        assert!(!self.ptr.is_null());
        let mut out = Q4HalStats::default();
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        let status = unsafe { q4_hal_stats(self.ptr, &raw mut out) };
        if status != Q4_OK {
            return Err(format!("q4_hal_stats failed: {}", status_label(status)));
        }
        Ok(out)
    }
}

impl Drop for HalHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
            unsafe {
                q4_hal_destroy(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

fn build_c_decode_lane(lane: &DecodeLaneArgs<'_>) -> Result<Q4DecodeLane, String> {
    if lane.tokens.is_empty() || lane.tokens.len() > Q4_MAX_SPEC_TOKENS {
        return Err("invalid decode lane token count".to_owned());
    }
    let mut tok_arr = [0u32; Q4_MAX_SPEC_TOKENS];
    for (dst, src) in tok_arr.iter_mut().zip(lane.tokens.iter()) {
        *dst = *src;
    }
    let n_tokens = u32::try_from(lane.tokens.len())
        .map_err(|_| "decode token count exceeds u32".to_owned())?;
    let n_kv_pages = u32::try_from(lane.kv_pages.len())
        .map_err(|_| "decode kv page count exceeds u32".to_owned())?;
    Ok(Q4DecodeLane {
        slot_id: lane.slot_id,
        pos: lane.pos,
        n_tokens,
        tokens: tok_arr,
        prev_token_1: lane.prev_token_1,
        prev_token_2: lane.prev_token_2,
        n_kv_pages,
        kv_pages: lane.kv_pages.as_ptr(),
        temperature: lane.temperature,
        top_k: lane.top_k,
        top_p: lane.top_p,
        rng_seed: lane.rng_seed,
    })
}

fn to_cstring(value: &str, field: &str) -> Result<CString, String> {
    CString::new(value).map_err(|_| format!("{field} contains interior nul byte"))
}

fn to_opt_cstring(value: Option<&str>, field: &str) -> Result<Option<CString>, String> {
    match value {
        Some(v) if !v.is_empty() => Ok(Some(to_cstring(v, field)?)),
        _ => Ok(None),
    }
}

fn format_hal_err(op: &str, status: Q4Status, buf: &[c_char; ERR_BUF_CAP]) -> String {
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let detail = if nul_pos > 0 {
        #[expect(unsafe_code, reason = "C FFI boundary to libqwen4_hal")]
        unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    } else {
        "no detail".to_owned()
    };
    format!("{op} failed ({}): {detail}", status_label(status))
}
