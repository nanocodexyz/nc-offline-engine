#![forbid(unsafe_code)]

mod agents;
mod device;
mod disk;
mod invariants;
mod progress;
mod rng;
mod sim_backend;

use crate::agents::{MODELS, Workload};
use crate::sim_backend::{Coverage, run_seed};
use engine_core::CanaryFlags;
use std::env;
use std::io::{self, Write};
use std::process::ExitCode;

const ALL_CANARY_NAMES: [&str; 19] = [
    "leak_kv_page",
    "double_free_slot",
    "skip_ane_fallback",
    "corrupt_prefix_match",
    "exceed_memory_budget",
    "bad_spec_rollback",
    "release_while_active",
    "drop_refcount",
    "evict_queued_prefix",
    "stale_slot_copy",
    "skip_prefix_rematch",
    "skip_page_adoption",
    "skip_slot_reset",
    "skip_preemption",
    "unfair_queue",
    "unfair_prefill",
    "starve_decode",
    "leak_ane_probe",
    "skip_weight_retry",
];

enum CliMode {
    Seeds { start: u64, end: u64 },
    Canary { name: String, start: u64, end: u64 },
    AllCanaries { start: u64, end: u64 },
    Agents(Workload),
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mode = match parse_args(&args) {
        Ok(m) => m,
        Err(msg) => {
            write_stderr(&format!(
                "ERROR {msg}
"
            ));
            return ExitCode::from(2);
        }
    };
    match mode {
        CliMode::Seeds { start, end } => run_seed_range(start, end),
        CliMode::Canary { name, start, end } => run_single_canary(&name, start, end),
        CliMode::AllCanaries { start, end } => run_all_canaries(start, end),
        CliMode::Agents(load) => run_agents(load),
    }
}

fn parse_args(args: &[String]) -> Result<CliMode, String> {
    if args.is_empty() {
        return Err(String::from(
            "usage: engine-sim --seeds START..END | --canary NAME | --all-canaries",
        ));
    }
    let mut seeds: Option<(u64, u64)> = None;
    let mut canary_name: Option<String> = None;
    let mut all_canaries = false;
    let mut agents: Option<Workload> = None;
    let mut idx: usize = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--seeds" => {
                idx += 1;
                let Some(raw) = args.get(idx) else {
                    return Err(String::from("--seeds requires START..END"));
                };
                seeds = Some(parse_seed_range(raw)?);
            }
            "--canary" => {
                idx += 1;
                let Some(raw) = args.get(idx) else {
                    return Err(String::from("--canary requires NAME"));
                };
                canary_name = Some(raw.clone());
            }
            "--all-canaries" => {
                all_canaries = true;
            }
            "--agents" => {
                idx += 1;
                let Some(raw) = args.get(idx) else {
                    return Err(String::from("--agents requires COUNT,CONTEXT,STEPS,PAGES"));
                };
                agents = Some(parse_workload(raw)?);
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
        idx += 1;
    }
    if let Some(load) = agents {
        return Ok(CliMode::Agents(load));
    }
    let (start, end) = seeds.unwrap_or((0, 64));
    if all_canaries {
        return Ok(CliMode::AllCanaries { start, end });
    }
    if let Some(name) = canary_name {
        return Ok(CliMode::Canary { name, start, end });
    }
    if let Some((s, e)) = seeds {
        return Ok(CliMode::Seeds { start: s, end: e });
    }
    Err(String::from("missing mode flag"))
}

fn parse_seed_range(raw: &str) -> Result<(u64, u64), String> {
    let Some((lhs, rhs)) = raw.split_once("..") else {
        return Err(format!("invalid seed range: {raw}"));
    };
    let start = lhs
        .parse::<u64>()
        .map_err(|_| format!("invalid start seed: {lhs}"))?;
    let end = rhs
        .parse::<u64>()
        .map_err(|_| format!("invalid end seed: {rhs}"))?;
    if end < start {
        return Err(format!("end seed {end} < start seed {start}"));
    }
    Ok((start, end))
}

fn parse_workload(raw: &str) -> Result<Workload, String> {
    let parts: Vec<u32> = raw
        .split(',')
        .map(|part| part.parse().map_err(|_| format!("invalid number: {part}")))
        .collect::<Result<_, _>>()?;
    let [agents, context, steps, pool_pages] = parts[..] else {
        return Err(format!("expected COUNT,CONTEXT,STEPS,PAGES, got {raw}"));
    };
    Ok(Workload {
        agents,
        context,
        steps,
        pool_pages,
        disk: true,
    })
}

/// Prints what each step of the workload costs, without and with the prefix cache on disk.
fn run_agents(load: Workload) -> ExitCode {
    for cost in MODELS {
        for disk in [false, true] {
            match agents::run(Workload { disk, ..load }, cost) {
                Ok(totals) => write_stdout(&format!("{}\n", totals.report(load, cost, disk))),
                Err(err) => {
                    write_stdout(&format!("FAIL {} disk={disk}: {err}\n", cost.name));
                    return ExitCode::FAILURE;
                }
            }
        }
    }
    ExitCode::SUCCESS
}

fn canary_flags_for(name: &str) -> Option<CanaryFlags> {
    let mut flags = CanaryFlags::none();
    match name {
        "leak_kv_page" => flags.leak_kv_page = true,
        "double_free_slot" => flags.double_free_slot = true,
        "skip_ane_fallback" => flags.skip_ane_fallback = true,
        "corrupt_prefix_match" => flags.corrupt_prefix_match = true,
        "exceed_memory_budget" => flags.exceed_memory_budget = true,
        "bad_spec_rollback" => flags.bad_spec_rollback = true,
        "release_while_active" => flags.release_while_active = true,
        "drop_refcount" => flags.drop_refcount = true,
        "evict_queued_prefix" => flags.evict_queued_prefix = true,
        "stale_slot_copy" => flags.stale_slot_copy = true,
        "skip_prefix_rematch" => flags.skip_prefix_rematch = true,
        "skip_page_adoption" => flags.skip_page_adoption = true,
        "skip_slot_reset" => flags.skip_slot_reset = true,
        "skip_preemption" => flags.skip_preemption = true,
        "unfair_queue" => flags.unfair_queue = true,
        "unfair_prefill" => flags.unfair_prefill = true,
        "starve_decode" => flags.starve_decode = true,
        "leak_ane_probe" => flags.leak_ane_probe = true,
        "skip_weight_retry" => flags.skip_weight_retry = true,
        _ => return None,
    }
    Some(flags)
}

fn run_seed_range(start: u64, end: u64) -> ExitCode {
    let mut passed: u64 = 0;
    let mut failed: u64 = 0;
    let mut coverage = Coverage::default();
    for seed in start..end {
        match run_seed(seed, CanaryFlags::none()) {
            Ok(seen) => {
                passed += 1;
                coverage.add(&seen);
            }
            Err(v) => {
                failed += 1;
                write_stdout(&format!(
                    "FAIL seed={seed} tick={} now_ms={} kind={} detail={}
",
                    v.tick, v.now_ms, v.kind, v.detail
                ));
            }
        }
    }
    write_stdout(&coverage.report());
    write_stdout(&format!(
        "RESULT passed={passed} failed={failed}
"
    ));
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_single_canary(name: &str, start: u64, end: u64) -> ExitCode {
    let Some(flags) = canary_flags_for(name) else {
        write_stderr(&format!(
            "ERROR unknown canary: {name}
"
        ));
        return ExitCode::from(2);
    };
    if check_canary_caught(name, flags, start, end) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_all_canaries(start: u64, end: u64) -> ExitCode {
    let mut caught: u32 = 0;
    let mut missed: u32 = 0;
    for name in ALL_CANARY_NAMES {
        let Some(flags) = canary_flags_for(name) else {
            missed += 1;
            continue;
        };
        if check_canary_caught(name, flags, start, end) {
            caught += 1;
        } else {
            missed += 1;
        }
    }
    write_stdout(&format!(
        "CANARIES caught={caught} missed={missed}
"
    ));
    if missed == 0 && caught == u32::try_from(ALL_CANARY_NAMES.len()).unwrap_or(0) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn check_canary_caught(name: &str, flags: CanaryFlags, start: u64, end: u64) -> bool {
    for seed in start..end {
        if let Err(v) = run_seed(seed, flags) {
            write_stdout(&format!(
                "CAUGHT canary={name} seed={seed} tick={} kind={} detail={}
",
                v.tick, v.kind, v.detail
            ));
            return true;
        }
    }
    write_stdout(&format!(
        "MISSED canary={name}
"
    ));
    false
}

fn write_stdout(msg: &str) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(msg.as_bytes());
    let _ = out.flush();
}

fn write_stderr(msg: &str) {
    let mut err = io::stderr().lock();
    let _ = err.write_all(msg.as_bytes());
    let _ = err.flush();
}
