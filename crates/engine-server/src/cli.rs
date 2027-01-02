use std::cmp::Reverse;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use engine_core::types::MAX_BATCH_LANES;

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8080;
const DEFAULT_MAX_CONCURRENT: u32 = 8;
const DEFAULT_MAX_KV_PAGES: u32 = 2048;
const DEFAULT_IDLE_RELEASE_SECS: u64 = 300;
const DEFAULT_METAL_BUDGET_GB: u64 = 22;
const DEFAULT_PREFIX_CACHE_GB: u64 = 16;
const MAX_LOOP_COUNT: u32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_dir: Option<PathBuf>,
    /// The drafter's folder; the folder `draft` beside the model without it.
    pub draft_dir: Option<PathBuf>,
    pub metallib: Option<PathBuf>,
    pub prefix_cache_dir: Option<PathBuf>,
    /// Most disk space for the files in `prefix_cache_dir`.
    pub prefix_cache_gb: u64,
    pub max_concurrent: u32,
    pub max_kv_pages: u32,
    pub idle_release_secs: u64,
    pub ane_enabled: bool,
    pub dflash_enabled: bool,
    pub metal_budget_gb: u64,
    /// Most memory for the model's experts; 0 loads all of them.
    pub expert_memory_gb: u64,
    /// Passes over the core layers of a looped model (Inkling); 0 takes the model's own count.
    pub loop_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedModelPaths {
    pub shard1: PathBuf,
    pub shard2: Option<PathBuf>,
    pub draft_dir: Option<PathBuf>,
    pub metallib: PathBuf,
    pub has_real_gguf: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParseOutcome {
    Config(ServerConfig),
    Help(String),
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_owned(),
            port: DEFAULT_PORT,
            model_dir: None,
            draft_dir: None,
            metallib: None,
            prefix_cache_dir: None,
            prefix_cache_gb: DEFAULT_PREFIX_CACHE_GB,
            max_concurrent: DEFAULT_MAX_CONCURRENT,
            max_kv_pages: DEFAULT_MAX_KV_PAGES,
            idle_release_secs: DEFAULT_IDLE_RELEASE_SECS,
            ane_enabled: false,
            dflash_enabled: true,
            metal_budget_gb: DEFAULT_METAL_BUDGET_GB,
            expert_memory_gb: 0,
            loop_count: 0,
        }
    }
}

impl ServerConfig {
    pub(crate) fn idle_release_ms(&self) -> u64 {
        if self.idle_release_secs == 0 {
            u64::MAX
        } else {
            self.idle_release_secs.saturating_mul(1_000)
        }
    }

    pub(crate) fn metal_budget_bytes(&self) -> u64 {
        self.metal_budget_gb.saturating_mul(1024 * 1024 * 1024)
    }

    pub(crate) fn prefix_cache_bytes(&self) -> u64 {
        self.prefix_cache_gb.saturating_mul(1024 * 1024 * 1024)
    }

    pub(crate) fn expert_memory_bytes(&self) -> u64 {
        self.expert_memory_gb.saturating_mul(1024 * 1024 * 1024)
    }

    pub(crate) fn bind_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.host.is_empty() {
            return Err("--host must not be empty".to_owned());
        }
        if self.max_concurrent == 0 || self.max_concurrent > MAX_BATCH_LANES {
            return Err(format!("--max-concurrent must be in 1..={MAX_BATCH_LANES}"));
        }
        if self.max_kv_pages == 0 {
            return Err("--max-kv-pages must be >= 1".to_owned());
        }
        if self.metal_budget_gb == 0 {
            return Err("--metal-budget-gb must be >= 1".to_owned());
        }
        if self.expert_memory_gb > 0 && self.ane_enabled {
            return Err("--expert-memory-gb cannot be used with --ane on".to_owned());
        }
        if self.loop_count > MAX_LOOP_COUNT {
            return Err(format!("--loop-count must be in 0..={MAX_LOOP_COUNT}"));
        }
        if self
            .prefix_cache_dir
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err("--prefix-cache-dir must not be empty".to_owned());
        }
        if let Some(dir) = &self.draft_dir
            && !dir.join("model.safetensors").is_file()
        {
            return Err(format!(
                "--draft-dir has no model.safetensors: {}",
                dir.display()
            ));
        }
        Ok(())
    }

    pub(crate) fn resolve_paths(&self) -> Result<ResolvedModelPaths, String> {
        let (shard1, shard2, beside_model, has_real_gguf) =
            resolve_model_dir(self.model_dir.as_deref())?;
        let draft_dir = self.draft_dir.clone().or(beside_model);
        let metallib = resolve_metallib(self.metallib.as_deref())?;
        Ok(ResolvedModelPaths {
            shard1,
            shard2,
            draft_dir,
            metallib,
            has_real_gguf,
        })
    }
}

pub(crate) fn parse_args<I>(args: I) -> Result<ParseOutcome, String>
where
    I: IntoIterator<Item = String>,
{
    let mut cfg = ServerConfig::default();
    let mut iter = args.into_iter();
    let _ = iter.next();

    while let Some(arg) = iter.next() {
        if arg == "-h" || arg == "--help" {
            return Ok(ParseOutcome::Help(usage_text()));
        }
        let (flag, inline_val) = split_flag(&arg);
        let value = match inline_val {
            Some(v) => v.to_owned(),
            None => iter
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?,
        };
        apply_flag(&mut cfg, flag, &value)?;
    }

    cfg.validate()?;
    Ok(ParseOutcome::Config(cfg))
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) => (k, Some(v)),
        None => (arg, None),
    }
}

fn apply_flag(cfg: &mut ServerConfig, flag: &str, value: &str) -> Result<(), String> {
    match flag {
        "--host" => value.clone_into(&mut cfg.host),
        "--port" => cfg.port = parse_u16(flag, value)?,
        "--model-dir" => cfg.model_dir = Some(PathBuf::from(value)),
        "--draft-dir" => cfg.draft_dir = Some(PathBuf::from(value)),
        "--metallib" => cfg.metallib = Some(PathBuf::from(value)),
        "--prefix-cache-dir" => cfg.prefix_cache_dir = Some(PathBuf::from(value)),
        "--prefix-cache-gb" => cfg.prefix_cache_gb = parse_u64(flag, value)?,
        "--max-concurrent" => cfg.max_concurrent = parse_u32(flag, value)?,
        "--max-kv-pages" => cfg.max_kv_pages = parse_u32(flag, value)?,
        "--idle-release-secs" => cfg.idle_release_secs = parse_u64(flag, value)?,
        "--ane" => cfg.ane_enabled = parse_on_off(flag, value)?,
        "--dflash" => cfg.dflash_enabled = parse_on_off(flag, value)?,
        "--metal-budget-gb" => cfg.metal_budget_gb = parse_u64(flag, value)?,
        "--expert-memory-gb" => cfg.expert_memory_gb = parse_u64(flag, value)?,
        "--loop-count" => cfg.loop_count = parse_u32(flag, value)?,
        other => return Err(format!("unknown argument: {other}")),
    }
    Ok(())
}

fn parse_u16(flag: &str, value: &str) -> Result<u16, String> {
    value
        .parse::<u16>()
        .map_err(|_| format!("invalid u16 for {flag}: {value}"))
}

fn parse_u32(flag: &str, value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .map_err(|_| format!("invalid u32 for {flag}: {value}"))
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("invalid u64 for {flag}: {value}"))
}

fn parse_on_off(flag: &str, value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        _ => Err(format!("{flag} expects on or off, got: {value}")),
    }
}

fn resolve_model_dir(
    model_dir: Option<&Path>,
) -> Result<(PathBuf, Option<PathBuf>, Option<PathBuf>, bool), String> {
    let Some(dir) = model_dir else {
        if cfg!(stub_hal) {
            return Ok((PathBuf::from("stub-shard1.gguf"), None, None, false));
        }
        return Err("--model-dir is required".to_owned());
    };
    if dir.is_file() {
        let parent = dir.parent().unwrap_or_else(|| Path::new("."));
        let shards = find_gguf_files(parent);
        let shard2 = shards.into_iter().find(|p| p != dir);
        let draft = detect_draft_dir(parent);
        return Ok((dir.to_path_buf(), shard2, draft, true));
    }
    let shards = find_gguf_files(dir);
    if shards.is_empty() {
        if cfg!(stub_hal) {
            return Ok((dir.join("stub-shard1.gguf"), None, None, false));
        }
        return Err(format!("no .gguf files found in {}", dir.display()));
    }
    let shard1 = shards[0].clone();
    let shard2 = shards.get(1).cloned();
    let draft = detect_draft_dir(dir);
    Ok((shard1, shard2, draft, true))
}

pub(crate) fn find_gguf_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            files.push(path);
        }
    }
    files.sort_by_key(|path| {
        let secondary = is_secondary_shard(path);
        let size = fs::metadata(path).map_or(0, |meta| meta.len());
        (secondary, Reverse(size), path.clone())
    });
    files
}

fn is_secondary_shard(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("ple-") || lower.starts_with("ple_") || lower.contains("-00002-of-") {
        return true;
    }
    lower.contains("ple") && !lower.contains("no-ple") && !lower.contains("no_ple")
}

fn detect_draft_dir(base: &Path) -> Option<PathBuf> {
    let candidate = base.join("draft");
    if candidate.is_dir() {
        Some(candidate)
    } else {
        None
    }
}

fn resolve_metallib(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.is_file() || cfg!(stub_hal) {
            return Ok(path.to_path_buf());
        }
        return Err(format!("metallib not found: {}", path.display()));
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        candidates.push(exe_dir.join("qwen4.metallib"));
        candidates.push(exe_dir.join("../../hal/build/qwen4.metallib"));
    }
    candidates.push(PathBuf::from("../../hal/build/qwen4.metallib"));
    candidates.push(PathBuf::from("hal/build/qwen4.metallib"));
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        candidates.push(PathBuf::from(manifest).join("../../hal/build/qwen4.metallib"));
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    if cfg!(stub_hal) {
        return Ok(PathBuf::from("qwen4.metallib"));
    }
    Err("qwen4.metallib not found; pass --metallib <path>".to_owned())
}

fn usage_text() -> String {
    let lines = [
        "nc-offline-server",
        "  --host <addr>                 (default 127.0.0.1)",
        "  --port <u16>                  (default 8080)",
        "  --model-dir <path>",
        "  --draft-dir <path>            (default: the folder draft beside the model, if there is one)",
        "  --metallib <path>",
        "  --prefix-cache-dir <path>     (default disabled)",
        "  --prefix-cache-gb <u64>       (default 16: most disk space for it)",
        "  --max-concurrent <u32>        (default 8, <= 8)",
        "  --max-kv-pages <u32>          (default 2048)",
        "  --idle-release-secs <u64>     (default 300; 0 disables)",
        "  --ane <on|off>                (default off)",
        "  --dflash <on|off>             (default on)",
        "  --metal-budget-gb <u64>       (default 22)",
        "  --expert-memory-gb <u64>      (default 0: all in memory; else the rest stay on the SSD)",
        "  --loop-count <u32>            (default 0: the model's own; looped models only, <= 6)",
    ];
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{ParseOutcome, ServerConfig, parse_args, usage_text};

    fn parse(args: &[&str]) -> Result<ServerConfig, String> {
        let all = std::iter::once("server").chain(args.iter().copied());
        match parse_args(all.map(str::to_owned))? {
            ParseOutcome::Config(cfg) => Ok(cfg),
            ParseOutcome::Help(_) => Err("help".to_owned()),
        }
    }

    #[test]
    fn expert_memory_is_unlimited_unless_asked() {
        assert_eq!(parse(&[]).map(|c| c.expert_memory_bytes()), Ok(0));
        assert_eq!(
            parse(&["--expert-memory-gb", "6"]).map(|c| c.expert_memory_bytes()),
            Ok(6 << 30)
        );
        assert!(parse(&["--expert-memory-gb", "six"]).is_err());
        assert!(usage_text().contains("--expert-memory-gb"));
    }

    #[test]
    fn the_prefix_cache_has_a_size_limit() {
        assert_eq!(parse(&[]).map(|c| c.prefix_cache_bytes()), Ok(16 << 30));
        assert_eq!(
            parse(&["--prefix-cache-gb=4"]).map(|c| c.prefix_cache_bytes()),
            Ok(4 << 30)
        );
        assert!(usage_text().contains("--prefix-cache-gb"));
    }

    #[test]
    fn a_draft_folder_without_weights_is_refused() {
        assert_eq!(parse(&[]).map(|c| c.draft_dir), Ok(None));
        let refused = parse(&["--draft-dir", "/nowhere/draft"]);
        assert!(refused.is_err_and(|e| e.contains("/nowhere/draft")));
        assert!(usage_text().contains("--draft-dir"));
    }

    #[test]
    fn expert_memory_and_the_neural_engine_exclude_each_other() {
        assert!(parse(&["--ane", "on"]).is_ok());
        assert!(parse(&["--ane", "on", "--expert-memory-gb=6"]).is_err());
        assert!(parse(&["--ane", "on", "--expert-memory-gb=0"]).is_ok());
    }
}
