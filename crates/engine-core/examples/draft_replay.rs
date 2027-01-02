//! Replays the drafting decisions over recorded drafts, without a model:
//! `draft_replay [--table <file>] [--known | --start <plain>,<others>] [--lanes n] [--labels] <trace>...`.
//! A trace holds the drafter's candidates at every token of a greedy reply (`hal/tests/test_draft_bench`
//! writes them). Steps take the times of `CostTable::QWEN4`, or those of the file. The controller starts from
//! `CostTable::QWEN4` and has to learn the file's, unless they are known. With `--start` it starts from the true times
//! multiplied by two factors, one for steps of one row and one for longer steps and drafts.
use engine_core::CanaryFlags;
use engine_core::drafting::{CostTable, DRAFT_CANDIDATES, DraftLattice, StepCosts};
use engine_core::speculator::{
    DEFAULT_SUFFIX_CAPACITY, DraftStrategy, LaneDraft, LaneStep, LaneView, SpecController,
    SuffixCache,
};
use engine_core::types::RequestId;
use std::collections::BTreeMap;

/// `table` with the time of steps of one row multiplied by `plain`, the others and the draft by `others`.
fn scaled(mut table: CostTable, plain: f32, others: f32) -> CostTable {
    for (rows, short, long) in &mut table.steps {
        let factor = if *rows == 1 { plain } else { others };
        (*short, *long) = (*short * factor, *long * factor);
    }
    table.draft = (table.draft.0 * others, table.draft.1 * others);
    table
}

/// The step times that `test_draft_bench report` measured: lines of rows, short and long, and one for the draft.
fn read_table(text: &str) -> Option<CostTable> {
    let mut table = CostTable::QWEN4;
    let mut at = 0;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split_whitespace();
        let name = words.next()?;
        let (short, long) = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
        if name == "draft" {
            table.draft = (short, long);
        } else {
            *table.steps.get_mut(at)? = (name.parse().ok()?, short, long);
            at += 1;
        }
    }
    (at == table.steps.len()).then_some(table)
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn word(&mut self) -> Option<[u8; 4]> {
        let (head, rest) = self.0.split_first_chunk::<4>()?;
        self.0 = rest;
        Some(*head)
    }
    fn int(&mut self) -> Option<u32> {
        self.word().map(u32::from_le_bytes)
    }
}

struct Trace {
    prompt: usize,
    text: Vec<u32>,
    drafts: Vec<DraftLattice>,
}

fn read_trace(bytes: &[u8]) -> Option<Trace> {
    let mut r = Reader(bytes);
    let (prompt, total, drafts) = (r.int()?, r.int()?, r.int()?);
    let text = (0..total).map(|_| r.int()).collect::<Option<Vec<_>>>()?;
    let mut lattices = Vec::new();
    for _ in 0..drafts {
        let positions = usize::try_from(r.int()?).ok()?;
        let mut lattice = DraftLattice::default();
        for _ in 0..7 {
            let mut row = [0; DRAFT_CANDIDATES];
            for token in &mut row {
                *token = r.int()?;
            }
            lattice.tokens.push(row);
        }
        for _ in 0..7 {
            let mut table = [[0.0; DRAFT_CANDIDATES]; DRAFT_CANDIDATES];
            for score in table.iter_mut().flatten() {
                *score = f32::from_le_bytes(r.word()?);
            }
            lattice.scores.push(table);
        }
        lattice.tokens.truncate(positions);
        lattice.scores.truncate(positions);
        lattices.push(lattice);
    }
    Some(Trace {
        prompt: usize::try_from(prompt).ok()?,
        text,
        drafts: lattices,
    })
}

struct Lane<'a> {
    trace: &'a Trace,
    at: usize,
    cache: SuffixCache,
}

#[derive(Debug, Default, Clone, Copy)]
struct Sums {
    tokens: u32,
    ms: f32,
    plain_ms: f32,
    always_ms: f32,
    best_ms: f32,
    steps: u32,
    runs: u32,
    copies: u32,
    proposed: u32,
    accepted: u32,
    /// Tokens written when the controller last had the time of a step wrong by more than `TIME_OFF`.
    off_until: u32,
}

/// Just over what the controller leaves alone.
const TIME_OFF: f32 = 0.15;

fn to_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn matching(proposals: &[u32], text: &[u32]) -> usize {
    let pairs = proposals.iter().zip(text);
    pairs.take_while(|(a, b)| a == b).count()
}

/// Milliseconds for the trace's reply with seven proposals in every step, and with the best number of the drafter's
/// or none, known in advance.
fn bounds(trace: &Trace, end: usize, truth: &StepCosts) -> (f32, f32) {
    let first = trace.prompt;
    let right: Vec<usize> = (first..end)
        .map(|at| {
            let chain: Vec<u32> = trace.drafts[at - first]
                .chain()
                .iter()
                .map(|p| p.token)
                .collect();
            matching(&chain, &trace.text[at + 1..])
        })
        .collect();
    let (mut at, mut always) = (first, 0.0);
    while at < end {
        let pos = to_u32(at);
        always += truth.draft_ms(pos) + truth.step_ms(8, pos);
        at += right[at - first] + 1;
    }
    // Backwards: the least time from each token to the end.
    let mut least = vec![0.0f32; end - first + 1];
    for at in (first..end).rev() {
        let pos = to_u32(at);
        let after = |n: usize| least[(at - first + n).min(end - first)];
        let mut best = truth.step_ms(1, pos) + after(1);
        for k in 1..=right[at - first] {
            let ms = truth.draft_ms(pos) + truth.step_ms(to_u32(k + 1), pos) + after(k + 1);
            best = best.min(ms);
        }
        least[at - first] = best;
    }
    (always, least[0])
}

fn replay(traces: &[&Trace], table: CostTable, truth: &StepCosts, labels: bool) -> Option<Sums> {
    let mut ctrl = SpecController::with_costs(true, CanaryFlags::none(), table);
    let mut lanes: Vec<Lane<'_>> = Vec::new();
    for (n, trace) in traces.iter().enumerate() {
        ctrl.register_lane(RequestId(u64::from(to_u32(n)) + 1));
        let mut cache = SuffixCache::new(DEFAULT_SUFFIX_CAPACITY);
        cache.ingest(&trace.text[..=trace.prompt]);
        let at = trace.prompt;
        lanes.push(Lane { trace, at, cache });
    }
    let ends: Vec<usize> = traces
        .iter()
        .map(|t| t.prompt + t.drafts.len().saturating_sub(64))
        .collect();
    let ids: Vec<RequestId> = (1..=u64::from(to_u32(traces.len())))
        .map(RequestId)
        .collect();
    let mut sums = Sums::default();
    while lanes.iter().zip(&ends).all(|(lane, end)| lane.at < *end) {
        let views: Vec<LaneView<'_>> = lanes
            .iter()
            .zip(&ids)
            .map(|(lane, id)| LaneView {
                req_id: *id,
                cache: &lane.cache,
                history: &lane.trace.text[..=lane.at],
                most: 4096,
            })
            .collect();
        let plans = ctrl.plan_step(&views);
        let mut runs = 0;
        let drafts: Vec<LaneDraft<'_>> = lanes
            .iter()
            .zip(&plans)
            .zip(&ids)
            .map(|((lane, plan), id)| {
                let ran = matches!(plan.strategy, DraftStrategy::DFlash2 { .. });
                runs += u32::from(ran);
                LaneDraft {
                    req_id: *id,
                    lattice: ran.then(|| &lane.trace.drafts[lane.at - lane.trace.prompt]),
                    pos: to_u32(lane.at),
                    most: if ran { 7 } else { plan.horizon },
                    stops: &[],
                }
            })
            .collect();
        let proposals: Vec<Vec<u32>> = if runs > 0 {
            ctrl.choose_step(&drafts)
        } else {
            plans.iter().map(|p| p.draft_tokens.clone()).collect()
        };
        let pos = lanes.iter().map(|l| to_u32(l.at)).max()?;
        let n = to_u32(lanes.len());
        let mut rows = 0;
        let mut steps = Vec::new();
        for (lane, (proposed, id)) in lanes.iter().zip(proposals.iter().zip(&ids)) {
            let text = &lane.trace.text[lane.at + 1..];
            let accepted = matching(proposed, text);
            rows += to_u32(proposed.len()) + 1;
            ctrl.observe_tokens(*id, &text[..=accepted]);
            steps.push(LaneStep {
                req_id: *id,
                proposals: to_u32(proposed.len()),
                tokens: to_u32(accepted) + 1,
            });
            sums.proposed += to_u32(proposed.len());
            sums.accepted += to_u32(accepted);
        }
        let ms =
            truth.step_ms(rows, pos) + truth.draft_ms(pos) * f32::from(u16::try_from(runs).ok()?);
        let costs = ctrl.costs();
        let step_ms = if rows == n {
            costs.plain_ms(n, pos)
        } else {
            costs.step_ms(rows, pos)
        };
        let believed = step_ms + costs.draft_ms(pos) * f32::from(u16::try_from(runs).ok()?);
        if (believed / ms - 1.0).abs() > TIME_OFF {
            sums.off_until = sums.tokens + to_u32(lanes.len());
        }
        ctrl.finish_step(&steps, pos, ms);
        for (lane, step) in lanes.iter_mut().zip(&steps) {
            let accepted = step.tokens - 1;
            let (start, count) = (to_u32(lane.at), step.proposals);
            ctrl.verify_and_update(step.req_id, start, count, accepted, step.tokens)
                .ok()?;
            for _ in 0..step.tokens {
                lane.at += 1;
                lane.cache.push_token(lane.trace.text[lane.at]);
                sums.plain_ms += truth.step_ms(n, pos) / f32::from(u16::try_from(n).ok()?);
            }
            sums.tokens += step.tokens;
        }
        sums.ms += ms;
        sums.steps += 1;
        sums.runs += runs;
        sums.copies += u32::from(runs == 0 && rows > n);
        if labels {
            println!(
                "{} {rows} {runs} {:.1}",
                lanes[0].at - lanes[0].trace.prompt,
                ms
            );
        }
    }
    if let ([trace], [end]) = (traces, ends.as_slice()) {
        (sums.always_ms, sums.best_ms) = bounds(trace, *end, truth);
    }
    Some(sums)
}

#[expect(clippy::cast_precision_loss, reason = "a few thousand tokens")]
fn print(name: &str, s: &Sums) {
    let speed = |ms: f32| {
        if ms > 0.0 {
            s.tokens as f32 / ms * 1000.0
        } else {
            0.0
        }
    };
    println!(
        "{name:<14} {:6.1} tok/s | plain {:5.1} ({:+5.1}%) | 8 rows always {:5.1} | best possible {:5.1} | {} tokens, {} steps, drafter in {}, \
         copies in {}, accepted {} of {}, times off until token {}",
        speed(s.ms),
        speed(s.plain_ms),
        (s.plain_ms / s.ms - 1.0) * 100.0,
        speed(s.always_ms),
        speed(s.best_ms),
        s.tokens,
        s.steps,
        s.runs,
        s.copies,
        s.accepted,
        s.proposed,
        s.off_until
    );
}

fn main() {
    let (mut known, mut labels, mut lanes) = (false, false, 1usize);
    let mut truth = CostTable::QWEN4;
    let mut start: Option<(f32, f32)> = None;
    let mut traces: Vec<(String, Trace)> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--start" => {
                let read = args.next().and_then(|f| {
                    let (plain, others) = f.split_once(',')?;
                    Some((plain.parse().ok()?, others.parse().ok()?))
                });
                let Some(factors) = read else {
                    eprintln!("--start takes two factors: <plain>,<others>");
                    return;
                };
                start = Some(factors);
            }
            "--table" => {
                let read = args.next().and_then(|p| std::fs::read_to_string(p).ok());
                let Some(table) = read.as_deref().and_then(read_table) else {
                    eprintln!("cannot read the table of step times");
                    return;
                };
                truth = table;
            }
            "--known" => known = true,
            "--labels" => labels = true,
            "--lanes" => lanes = args.next().and_then(|n| n.parse().ok()).unwrap_or(1),
            path => {
                let Some(trace) = std::fs::read(path).ok().and_then(|b| read_trace(&b)) else {
                    eprintln!("cannot read {path}");
                    continue;
                };
                let name = std::path::Path::new(path)
                    .file_stem()
                    .and_then(|s| s.to_str());
                traces.push((name.unwrap_or(path).to_owned(), trace));
            }
        }
    }
    let truth = StepCosts::new(truth);
    let start = match start {
        Some((plain, others)) => scaled(*truth.table(), plain, others),
        None if known => *truth.table(),
        None => CostTable::QWEN4,
    };
    let mut kinds: BTreeMap<String, Sums> = BTreeMap::new();
    for first in 0..traces.len() {
        // Lanes of the same kind run together.
        let kind = |name: &str| {
            name.chars()
                .filter(|c| !c.is_ascii_digit())
                .collect::<String>()
        };
        let own = kind(&traces[first].0);
        let group: Vec<&Trace> = traces[first..]
            .iter()
            .filter(|(name, _)| kind(name) == own)
            .take(lanes)
            .map(|(_, trace)| trace)
            .collect();
        if group.len() < lanes {
            continue;
        }
        let Some(sums) = replay(&group, start, &truth, labels) else {
            eprintln!("the controller refused a step of {}", traces[first].0);
            continue;
        };
        print(&traces[first].0, &sums);
        let total = kinds.entry(own).or_default();
        total.tokens += sums.tokens;
        total.ms += sums.ms;
        total.plain_ms += sums.plain_ms;
        total.always_ms += sums.always_ms;
        total.best_ms += sums.best_ms;
        total.steps += sums.steps;
        total.runs += sums.runs;
        total.copies += sums.copies;
        total.accepted += sums.accepted;
        total.proposed += sums.proposed;
        total.off_until = total.off_until.max(sums.off_until);
    }
    println!();
    for (kind, sums) in &kinds {
        print(kind, sums);
    }
}
