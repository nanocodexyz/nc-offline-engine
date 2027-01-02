//! Measures the engine with one load of the model:
//! `measure <model dir> <metallib> <out dir> <token id file>...`.
//! Each file holds a prompt's token ids as text. For every prompt: the time to read it, and the speed of its greedy reply
//! without and with the draft controller, in the order without, with, with, without. After the last two prompts, a short
//! and a long one, also the time of steps by their rows. `costs.txt` in the out dir then holds these as a table for
//! `draft_replay --table`. `REPLY` sets the length of the replies (200, and 140 at least).

#[expect(dead_code, reason = "the server uses the rest")]
#[path = "../src/hal_ffi.rs"]
mod hal_ffi;

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use engine_core::CanaryFlags;
use engine_core::drafting::{COST_ENTRIES, CostTable};
use engine_core::speculator::{
    DEFAULT_SUFFIX_CAPACITY, DraftStrategy, LaneDraft, LaneStep, LaneView, SpecController,
    SuffixCache,
};
use engine_core::types::RequestId;
use hal_ffi::{DecodeLaneArgs, HalHandle, HalInitConfig, PrefillArgs, Q4_DFLASH_BLOCK_SIZE};

const PAGES: u32 = 1024;
const CHUNK: usize = 1024;
/// Steps of 64 rows verify a reply of this length twice.
const LEAST_REPLY: usize = 140;
/// The slot after the prompt, and the one that replies are written in.
const PROMPT_SLOT: u32 = 1;
const REPLY_SLOT: u32 = 2;

fn to_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn ms_since(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1000.0
}

fn median(mut all: Vec<f32>) -> f32 {
    all.sort_by(f32::total_cmp);
    all.get(all.len() / 2).copied().unwrap_or(0.0)
}

fn open(dir: &str, metallib: &str) -> Result<HalHandle, String> {
    let names = [
        (
            "Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf",
            "ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf",
        ),
        (
            "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    ];
    let found = names.iter().find(|n| Path::new(dir).join(n.0).exists());
    let (first, second) = found.ok_or_else(|| format!("no model in {dir}"))?;
    let budget = if std::env::var_os("Q4_REPEAT_LAYERS").is_some() {
        5
    } else {
        22
    };
    let mut hal = HalHandle::create(&HalInitConfig {
        gguf_shard1_path: format!("{dir}/{first}"),
        gguf_shard2_path: Some(format!("{dir}/{second}")),
        draft_dir_path: Some(format!("{dir}/draft")),
        metallib_path: metallib.to_owned(),
        max_kv_pages: PAGES,
        max_state_slots: 4,
        enable_ane: false,
        ane_min_tokens: 0,
        enable_dflash: true,
        enable_fp16_ane: false,
        metal_budget_bytes: budget << 30,
        expert_memory_bytes: 0,
        loop_count: 0,
    })?;
    let _ = hal.acquire_residency()?;
    Ok(hal)
}

#[derive(Default)]
struct Reply {
    /// Time and tokens of the steps after the first two.
    ms: f32,
    tokens: u32,
    steps: u32,
    drafts: u32,
    accepted: u32,
}

impl Reply {
    fn add(&mut self, other: &Self) {
        self.ms += other.ms;
        self.tokens += other.tokens;
        self.steps += other.steps;
        self.drafts += other.drafts;
        self.accepted += other.accepted;
    }

    fn speed(&self) -> f32 {
        per_second(self.tokens, self.ms)
    }
}

#[expect(clippy::cast_precision_loss, reason = "a few thousand tokens")]
fn per_second(tokens: u32, ms: f32) -> f32 {
    tokens as f32 / ms.max(0.001) * 1000.0
}

struct Bench {
    hal: HalHandle,
    pages: Vec<u32>,
    length: usize,
    eos: u32,
}

impl Bench {
    /// Reads the prompt, keeps its state and returns the first token after it and the milliseconds taken.
    fn read(&mut self, prompt: &[u32]) -> Result<(u32, f32), String> {
        self.hal.reset_slot(0)?;
        let pad = self.hal.info().pad_token_id;
        let before = |at: usize, n: usize| at.checked_sub(n).map_or(pad, |i| prompt[i]);
        let start = Instant::now();
        let mut next = 0;
        for at in (0..prompt.len()).step_by(CHUNK) {
            let end = (at + CHUNK).min(prompt.len());
            let out = self.hal.prefill(&PrefillArgs {
                slot_id: 0,
                start_pos: to_u32(at),
                tokens: &prompt[at..end],
                kv_pages: &self.pages,
                use_ane: false,
                want_logits: end == prompt.len(),
                prev_token_1: before(at, 1),
                prev_token_2: before(at, 2),
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                rng_seed: 0,
                next_tokens: &[],
                checkpoint_slot_id: 0,
                checkpoint_offset: 0,
            })?;
            next = out.next_token;
        }
        let ms = ms_since(start);
        self.hal.copy_slot(0, PROMPT_SLOT)?;
        Ok((next, ms))
    }

    /// A step that verifies `proposals` after the last token of `text`. Returns the tokens it wrote.
    fn step(&mut self, text: &[u32], proposals: &[u32]) -> Result<Vec<u32>, String> {
        let at = text.len() - 1;
        let mut tokens = vec![text[at]];
        tokens.extend(proposals);
        let out = self.hal.decode_batch(&[DecodeLaneArgs {
            slot_id: REPLY_SLOT,
            pos: to_u32(at),
            tokens: &tokens,
            prev_token_1: text[at - 1],
            prev_token_2: text[at - 2],
            kv_pages: &self.pages,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            rng_seed: 0,
        }])?;
        let lane = &out.lanes[0];
        let wrote = usize::try_from(lane.emitted_count).unwrap_or(1);
        Ok(lane.emitted_tokens[..wrote.clamp(1, tokens.len())].to_vec())
    }

    /// Writes the reply after `text` without drafts.
    fn plain(&mut self, text: &mut Vec<u32>) -> Result<Reply, String> {
        self.hal.copy_slot(PROMPT_SLOT, REPLY_SLOT)?;
        let (mut reply, end) = (Reply::default(), text.len() + self.length);
        while text.len() < end && text.last() != Some(&self.eos) {
            let start = Instant::now();
            let wrote = self.step(text, &[])?;
            text.extend(&wrote);
            reply.steps += 1;
            if reply.steps > 2 {
                reply.ms += ms_since(start);
                reply.tokens += 1;
            }
        }
        Ok(reply)
    }

    /// Writes the reply after `text` the way the server does for a request that runs alone.
    fn drafted(
        &mut self,
        ctrl: &mut SpecController,
        id: RequestId,
        text: &mut Vec<u32>,
    ) -> Result<Reply, String> {
        self.hal.copy_slot(PROMPT_SLOT, REPLY_SLOT)?;
        ctrl.register_lane(id);
        let mut cache = SuffixCache::new(DEFAULT_SUFFIX_CAPACITY);
        cache.ingest(text);
        let (mut reply, end) = (Reply::default(), text.len() + self.length);
        while text.len() < end && text.last() != Some(&self.eos) {
            let start = Instant::now();
            let at = to_u32(text.len() - 1);
            let plan = ctrl
                .plan_step(&[LaneView {
                    req_id: id,
                    cache: &cache,
                    history: text,
                    most: to_u32(end - text.len() - 1),
                }])
                .pop()
                .ok_or("no plan")?;
            let lattice = if matches!(plan.strategy, DraftStrategy::DFlash2 { .. }) {
                reply.drafts += 1;
                let last = text[text.len() - 1];
                Some(
                    self.hal
                        .draft_lattice(REPLY_SLOT, last, at, Q4_DFLASH_BLOCK_SIZE)?,
                )
            } else {
                None
            };
            let proposals = ctrl
                .choose_step(&[LaneDraft {
                    req_id: id,
                    lattice: lattice.as_ref(),
                    pos: at,
                    most: plan.most(),
                    stops: &[self.eos],
                }])
                .pop()
                .unwrap_or_default();
            let wrote = self.step(text, &proposals)?;
            let (proposed, tokens) = (to_u32(proposals.len()), to_u32(wrote.len()));
            ctrl.finish_step(
                &[LaneStep {
                    req_id: id,
                    proposals: proposed,
                    tokens,
                }],
                at,
                ms_since(start),
            );
            ctrl.observe_tokens(id, &wrote);
            ctrl.verify_and_update(id, at, proposed, tokens - 1, tokens)
                .map_err(|e| format!("{e:?}"))?;
            cache.ingest(&wrote);
            text.extend(&wrote);
            reply.steps += 1;
            reply.accepted += tokens - 1;
            if reply.steps > 2 {
                reply.ms += ms_since(start);
                reply.tokens += tokens;
            }
        }
        ctrl.remove_lane(id);
        Ok(reply)
    }

    /// Milliseconds of a step of `rows` rows that verifies the known reply, after a draft if `draft`.
    fn timed(
        &mut self,
        known: &[u32],
        prompt: usize,
        rows: u32,
        draft: bool,
    ) -> Result<f32, String> {
        let rows = usize::try_from(rows).unwrap_or(1);
        let mut all = Vec::new();
        let (mut at, mut since_start) = (known.len(), 0);
        for _ in 0..if rows <= 8 { 26 } else { 12 } {
            if at + rows + 1 > known.len() {
                self.hal.copy_slot(PROMPT_SLOT, REPLY_SLOT)?;
                (at, since_start) = (prompt + 1, 0);
            }
            if at + rows + 1 > known.len() {
                break;
            }
            let start = Instant::now();
            if draft {
                let _ = self.hal.draft_lattice(
                    REPLY_SLOT,
                    known[at - 1],
                    to_u32(at - 1),
                    Q4_DFLASH_BLOCK_SIZE,
                )?;
            }
            at += self.step(&known[..at], &known[at..at + rows - 1])?.len();
            since_start += 1;
            // The first step after a copy waits for it.
            if since_start > 1 {
                all.push(ms_since(start));
            }
        }
        Ok(median(all))
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let [dir, metallib, out, files @ ..] = args else {
        return Err(
            "usage: measure <model dir> <metallib> <out dir> <token id file>...".to_owned(),
        );
    };
    let hal = open(dir, metallib)?;
    let length = std::env::var("REPLY").ok().and_then(|n| n.parse().ok());
    let mut bench = Bench {
        eos: hal.info().eos_token_id,
        hal,
        pages: (0..PAGES).collect(),
        length: length.unwrap_or(200).max(LEAST_REPLY),
    };
    // One controller for all, as in the server: what it learns about the machine stays.
    let mut ctrl = SpecController::with_costs(true, CanaryFlags::none(), CostTable::QWEN4);
    let (mut all_plain, mut all_drafted) = (Reply::default(), Reply::default());
    let mut columns: Vec<[f32; COST_ENTRIES + 1]> = Vec::new();
    let mut id = 0;
    for (n, file) in files.iter().enumerate() {
        let read = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        let prompt: Vec<u32> = read
            .split_whitespace()
            .filter_map(|w| w.parse().ok())
            .collect();
        if prompt.len() < 3 {
            return Err(format!("{file} holds no prompt"));
        }
        let name = Path::new(file).file_stem().and_then(|s| s.to_str());
        let (first, prompt_ms) = bench.read(&prompt)?;
        let mut from = prompt.clone();
        from.push(first);
        let (mut plain, mut drafted) = (Reply::default(), Reply::default());
        let (mut known, mut same) = (Vec::new(), usize::MAX);
        for with in [false, true, true, false] {
            let mut text = from.clone();
            if with {
                id += 1;
                drafted.add(&bench.drafted(&mut ctrl, RequestId(id), &mut text)?);
                let pairs = text.iter().zip(&known);
                same = same.min(pairs.take_while(|(a, b)| a == b).count() - prompt.len());
            } else {
                plain.add(&bench.plain(&mut text)?);
                known = text;
            }
        }
        println!(
            "{:<14} prompt {:5} tokens, {:6.1} tok/s | reply {:5.1} tok/s, with drafts {:5.1} ({:+.1}%) | {} steps for {} tokens, {} drafts, \
             {} accepted, same reply for {} of {} tokens",
            name.unwrap_or(file),
            prompt.len(),
            per_second(to_u32(prompt.len()), prompt_ms),
            plain.speed(),
            drafted.speed(),
            (drafted.speed() / plain.speed() - 1.0) * 100.0,
            drafted.steps,
            drafted.tokens,
            drafted.drafts,
            drafted.accepted,
            same,
            known.len() - prompt.len()
        );
        all_plain.add(&plain);
        all_drafted.add(&drafted);
        if n + 2 < files.len() {
            continue;
        }
        let mut column = [0.0; COST_ENTRIES + 1];
        for (ms, (rows, ..)) in column.iter_mut().zip(CostTable::QWEN4.steps) {
            *ms = bench.timed(&known, prompt.len(), rows, false)?;
            println!("  {rows:2} rows: {ms:.2} ms");
        }
        let eight = bench.timed(&known, prompt.len(), 8, false)?;
        column[COST_ENTRIES] = bench.timed(&known, prompt.len(), 8, true)? - eight;
        println!("  a draft adds {:.2} ms to 8 rows", column[COST_ENTRIES]);
        columns.push(column);
    }
    println!(
        "{:<14} reply {:5.1} tok/s, with drafts {:5.1} ({:+.1}%)",
        "all",
        all_plain.speed(),
        all_drafted.speed(),
        (all_drafted.speed() / all_plain.speed() - 1.0) * 100.0
    );
    if let (Some(short), Some(long)) = (columns.first(), columns.last()) {
        let mut table = "# rows, ms after the short prompt, ms after the long one\n".to_owned();
        for (at, (a, b)) in short.iter().zip(long).enumerate() {
            let name = CostTable::QWEN4.steps.get(at);
            let name = name.map_or_else(|| "draft".to_owned(), |step| step.0.to_string());
            writeln!(table, "{name} {a:.1} {b:.1}").map_err(|e| e.to_string())?;
        }
        std::fs::write(Path::new(out).join("costs.txt"), table).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            std::process::ExitCode::FAILURE
        }
    }
}
