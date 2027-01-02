//! What drafting is worth: the drafter's proposals, the chance that the model accepts them, and the
//! time a step takes. Everything that decides how many rows a step verifies is here.

use crate::types::MAX_DRAFT_TOKENS;

pub const DRAFT_POSITIONS: usize = 7;
pub const DRAFT_CANDIDATES: usize = 16;

const _: () = assert!(DRAFT_POSITIONS == MAX_DRAFT_TOKENS as usize);

/// A drafted token and the probability the drafter gives it after the tokens before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Proposal {
    pub token: u32,
    pub probability: f32,
}

/// The drafter's candidates for each position after the anchor. `scores[p][i][j]` rates candidate
/// `j` at position `p` after candidate `i` at the position before; position 0 uses `i = 0` alone.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DraftLattice {
    pub tokens: Vec<[u32; DRAFT_CANDIDATES]>,
    pub scores: Vec<[[f32; DRAFT_CANDIDATES]; DRAFT_CANDIDATES]>,
}

/// The share of `row[at]` in a softmax over `row`, 0 when that is no number.
fn softmax_at(row: &[f32; DRAFT_CANDIDATES], at: usize) -> f32 {
    let sum: f32 = row.iter().map(|s| (s - row[at]).exp()).sum();
    if sum >= 1.0 { sum.recip() } else { 0.0 }
}

impl DraftLattice {
    /// The likeliest token at each position after the one chosen before it.
    pub fn chain(&self) -> Vec<Proposal> {
        let mut previous = 0usize;
        let mut chain = Vec::with_capacity(self.tokens.len());
        for (tokens, scores) in self.tokens.iter().zip(&self.scores) {
            let row = &scores[previous];
            let best = (0..DRAFT_CANDIDATES).fold(0, |b, j| if row[j] > row[b] { j } else { b });
            chain.push(Proposal {
                token: tokens[best],
                probability: softmax_at(row, best),
            });
            previous = best;
        }
        chain
    }

    /// The probability the drafter gives each of `tokens` after the ones before it, 0 for one it does
    /// not list. Ends with the first such token, after which it has nothing to say.
    pub fn follow(&self, tokens: &[u32]) -> Vec<f32> {
        let mut previous = 0usize;
        let mut probabilities = Vec::new();
        for (token, (listed, scores)) in tokens.iter().zip(self.tokens.iter().zip(&self.scores)) {
            let Some(at) = listed.iter().position(|t| t == token) else {
                probabilities.push(0.0);
                break;
            };
            probabilities.push(softmax_at(&scores[previous], at));
            previous = at;
        }
        probabilities
    }
}

/// Milliseconds of a step by its rows on the machine and kernels a model was measured with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostTable {
    /// Rows, and the time after a short prompt and after `LONG_TOKENS`. Any other number of rows costs
    /// as much as the next one listed.
    pub steps: [(u32, f32, f32); COST_ENTRIES],
    /// What running the drafter for one lane adds to a step, short and long.
    pub draft: (f32, f32),
    /// The most rows of a step with more than one lane.
    pub batch_rows: u32,
}

pub const COST_ENTRIES: usize = 13;
const LONG_TOKENS: f32 = 13_000.0;

impl CostTable {
    /// Qwen4-35B-A3B in `IQ4_XS` on an M1 Max with 24 GPU cores. Measured with the
    /// model's first layers standing in for all 40, after 62 and after 12,529 tokens.
    pub const QWEN4: Self = Self {
        steps: [
            (1, 15.8, 17.4),
            (2, 22.4, 23.8),
            (3, 25.8, 27.5),
            (4, 27.5, 29.4),
            (5, 28.4, 31.6),
            (6, 31.3, 33.5),
            (7, 33.3, 35.2),
            (8, 35.0, 37.5),
            (12, 56.5, 60.7),
            (16, 65.9, 70.2),
            (24, 98.6, 109.3),
            (32, 129.2, 140.1),
            (64, 209.2, 223.1),
        ],
        draft: (7.0, 7.3),
        batch_rows: 8,
    };

    /// Inkling 2 Mini in `IQ4_NL` on the same machine; measured up to 8 rows, after 40 and after 3,673
    /// tokens; more rows are estimates.
    pub const INKLING2: Self = Self {
        steps: [
            (1, 20.7, 22.1),
            (2, 34.0, 36.8),
            (3, 43.2, 46.2),
            (4, 49.2, 53.6),
            (5, 53.9, 59.2),
            (6, 57.4, 63.2),
            (7, 62.0, 67.4),
            (8, 65.9, 70.3),
            (12, 165.0, 200.0),
            (16, 240.0, 285.0),
            (24, 350.0, 400.0),
            (32, 450.0, 510.0),
            (64, 850.0, 950.0),
        ],
        draft: (7.1, 7.6),
        batch_rows: 8,
    };
}

/// A timed step moves the learned time by this share of the difference, the first ones by more.
const COST_LEARNING: f32 = 1.0 / 16.0;
/// The table stands until the times of this machine are further off than this. Choices, and with them
/// the rounding of a reply, then do not depend on small variations in speed.
const COST_TOLERANCE: f32 = 0.12;
/// Times further off the table than this factor are not those of a model's steps.
const PLAUSIBLE_RATIO: f32 = 10.0;

/// Measured time over the table's, and the number of steps it rests on.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ratio {
    value: f32,
    steps: u32,
}

impl Ratio {
    const NEW: Self = Self {
        value: 1.0,
        steps: 0,
    };

    /// `relative`: a step's time over what the ratios so far say.
    fn learn(&mut self, relative: f32) {
        self.steps = self.steps.saturating_add(1);
        let share = COST_LEARNING.max(as_f32(self.steps + 1).recip());
        self.value *= 1.0 + share * (relative - 1.0);
    }
}

/// The time of a step by its rows: a table, corrected by what the steps of this process took.
#[derive(Debug, Clone, PartialEq)]
pub struct StepCosts {
    table: CostTable,
    steps: [Ratio; COST_ENTRIES],
    /// Steps of two and more lanes without proposals, by lanes. They have nothing to take back, so they may take less
    /// than as many rows of one lane.
    plain: [Ratio; MAX_PLAIN_LANES],
    /// How long the times of steps without proposals have stood, by lanes.
    ages: [PlainAge; MAX_PLAIN_LANES],
    draft: Ratio,
}

/// Steps since the last one without proposals, how many it takes until those have to be timed again, and in how many steps.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PlainAge {
    steps: u32,
    limit: u32,
    timed_in: u32,
}

const MAX_PLAIN_LANES: usize = 8;
/// Steps without proposals to time before the first draft, enough to bring a wrong time within `COST_TOLERANCE`. Without
/// them it would never show where every draft seems to pay.
const PLAIN_FIRST: u32 = 4;
/// Those times stand for so many steps with proposals, and twice as many each time after.
const PLAIN_STANDS: u32 = 16;
const PLAIN_STANDS_MOST: u32 = 1024;
/// They are timed again in fewer steps, as by then the times of the others are known, which they start from.
const PLAIN_AGAIN: u32 = 2;

#[expect(
    clippy::cast_precision_loss,
    reason = "rows, tokens and milliseconds, far below 2^24"
)]
pub(crate) fn as_f32(value: u32) -> f32 {
    value as f32
}

pub(crate) fn len_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

pub(crate) fn millis(us: u64) -> f32 {
    as_f32(u32::try_from(us).unwrap_or(u32::MAX)) / 1000.0
}

fn at_history((short, long): (f32, f32), pos: u32) -> f32 {
    short + (as_f32(pos) / LONG_TOKENS).min(1.0) * (long - short)
}

fn settled(ratio: f32) -> f32 {
    if (ratio - 1.0).abs() <= COST_TOLERANCE {
        1.0
    } else {
        ratio
    }
}

impl StepCosts {
    pub fn new(table: CostTable) -> Self {
        assert!(table.steps.windows(2).all(|w| w[0].0 < w[1].0));
        Self {
            table,
            steps: [Ratio::NEW; COST_ENTRIES],
            plain: [Ratio::NEW; MAX_PLAIN_LANES],
            ages: [PlainAge {
                steps: 0,
                limit: PLAIN_STANDS,
                timed_in: PLAIN_FIRST,
            }; MAX_PLAIN_LANES],
            draft: Ratio::NEW,
        }
    }

    pub fn table(&self) -> &CostTable {
        &self.table
    }

    fn entry(&self, rows: u32) -> usize {
        self.table
            .steps
            .iter()
            .position(|step| step.0 >= rows)
            .unwrap_or(COST_ENTRIES - 1)
    }

    /// Entries without steps of their own lie between the nearest ones that have some.
    fn ratio(&self, at: usize) -> f32 {
        let measured = |i: &usize| self.steps[*i].steps > 0;
        let below = (0..=at).rev().find(measured);
        let above = (at..COST_ENTRIES).find(measured);
        match (below, above) {
            (Some(b), Some(a)) if a > b => {
                let share = as_f32(len_u32(at - b)) / as_f32(len_u32(a - b));
                self.steps[b].value + share * (self.steps[a].value - self.steps[b].value)
            }
            (Some(i), _) | (None, Some(i)) => self.steps[i].value,
            (None, None) => 1.0,
        }
    }

    fn table_ms(&self, rows: u32, pos: u32) -> f32 {
        let (_, short, long) = self.table.steps[self.entry(rows)];
        at_history((short, long), pos)
    }

    /// The time of a step that verifies `rows` rows in all.
    pub fn step_ms(&self, rows: u32, pos: u32) -> f32 {
        self.table_ms(rows, pos) * settled(self.ratio(self.entry(rows)))
    }

    /// The time of a step without proposals.
    pub fn plain_ms(&self, lanes: u32, pos: u32) -> f32 {
        match self.plain_entry(lanes) {
            Some(at) if self.plain[at].steps > 0 => {
                self.table_ms(lanes, pos) * settled(self.plain[at].value)
            }
            _ => self.step_ms(lanes, pos),
        }
    }

    /// Whether steps of `lanes` lanes without proposals have been timed, so that drafts can be compared with them.
    pub(crate) fn knows_plain(&self, lanes: u32) -> bool {
        let timed = match self.plain_entry(lanes) {
            Some(at) => self.plain[at].steps,
            None => self.steps[self.entry(lanes)].steps,
        };
        let index = usize::try_from(lanes).map_or(0, |lanes| lanes.saturating_sub(1));
        timed >= self.ages.get(index).map_or(0, |age| age.timed_in)
    }

    /// Forgets the time of steps without proposals when none ran for long: the first ones may have been slow for another
    /// reason, such as weights still on their way into memory, and where every draft seems to pay nothing else would show it.
    fn age_plain(&mut self, lanes: u32, plain: bool) {
        let Some(age) = usize::try_from(lanes)
            .ok()
            .and_then(|lanes| self.ages.get_mut(lanes.checked_sub(1)?))
        else {
            return;
        };
        age.steps = if plain { 0 } else { age.steps + 1 };
        if age.steps < age.limit {
            return;
        }
        *age = PlainAge {
            steps: 0,
            limit: (age.limit * 2).min(PLAIN_STANDS_MOST),
            timed_in: PLAIN_AGAIN,
        };
        let at = self.entry(lanes);
        match self.plain_entry(lanes) {
            Some(at) => self.plain[at].steps = 0,
            None => self.steps[at].steps = 0,
        }
    }

    fn plain_entry(&self, lanes: u32) -> Option<usize> {
        let at = usize::try_from(lanes.checked_sub(1)?).ok()?;
        (at > 0 && at < self.plain.len()).then_some(at)
    }

    /// What one run of the drafter adds.
    pub fn draft_ms(&self, pos: u32) -> f32 {
        at_history(self.table.draft, pos) * settled(self.draft.value)
    }

    /// Learns from a step of `lanes` lanes and `rows` rows for which the drafter ran `drafts` times, `ms` from its
    /// first draft to its result.
    pub fn observe(&mut self, lanes: u32, rows: u32, drafts: u32, pos: u32, ms: f32) {
        self.age_plain(lanes, rows == lanes && drafts == 0);
        let at = self.entry(rows);
        if self.table.steps[at].0 != rows {
            return;
        }
        let drafting = as_f32(drafts) * at_history(self.table.draft, pos);
        let table = self.table_ms(rows, pos) + drafting;
        if !(table / PLAUSIBLE_RATIO..=table * PLAUSIBLE_RATIO).contains(&ms) {
            return;
        }
        let plain = self.plain_entry(lanes).filter(|_| rows == lanes);
        let own = match plain {
            Some(at) if self.plain[at].steps > 0 => self.plain[at].value,
            _ => self.ratio(at),
        };
        let expected = self.table_ms(rows, pos) * own + drafting * self.draft.value;
        // A stall, such as another program on the GPU, counts as twice the expected time at most.
        let relative = (ms / expected).clamp(0.5, 2.0);
        let learns = match plain {
            Some(at) => &mut self.plain[at],
            None => &mut self.steps[at],
        };
        learns.value = own;
        learns.learn(relative);
        if drafts > 0 {
            self.draft.learn(relative);
        }
    }

    /// Divides the rows of a step among its lanes, so that it brings the most tokens over what its time
    /// is worth at `rate` tokens a millisecond. `chances[l][i]` is the chance that the model accepts the
    /// first `i + 1` proposals of lane `l`; the step has at most `most` rows.
    pub fn split(&self, chances: &[&[f32]], rate: f32, pos: u32, most: u32) -> Split {
        let lanes = len_u32(chances.len());
        let mut taken = vec![0usize; chances.len()];
        let mut tokens = as_f32(lanes);
        let mut best = Split {
            proposals: taken.clone(),
            tokens,
            ms: self.plain_ms(lanes, pos),
        };
        for rows in lanes + 1..=most {
            let next = chances
                .iter()
                .enumerate()
                .filter_map(|(lane, c)| c.get(taken[lane]).map(|chance| (lane, *chance)))
                .fold(None, |best: Option<(usize, f32)>, this| match best {
                    Some(b) if b.1 >= this.1 => Some(b),
                    _ => Some(this),
                });
            let Some((lane, chance)) = next else { break };
            taken[lane] += 1;
            tokens += chance;
            let ms = self.step_ms(rows, pos);
            if tokens - rate * ms > best.worth(rate) {
                best = Split {
                    proposals: taken.clone(),
                    tokens,
                    ms,
                };
            }
        }
        best
    }
}

/// How many proposals of each lane a step verifies, the tokens to expect of it and its time.
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    pub proposals: Vec<usize>,
    pub tokens: f32,
    pub ms: f32,
}

impl Split {
    /// Tokens over those that its time is worth at `rate`.
    pub fn worth(&self, rate: f32) -> f32 {
        self.tokens - rate * self.ms
    }
}

fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

fn logistic(z: f32) -> f32 {
    (1.0 + (-z).exp()).recip()
}

/// The chance that the model accepts a proposal, given that it accepted those before it:
/// `logistic(SLOPE * logit(probability) + INTERCEPTS[position] + bias)`. Fitted to 49,000 proposals over 26 greedy
/// replies: code, edits, long prompts, mathematics, prose.
const SLOPE: f32 = 0.79;
const INTERCEPTS: [f32; DRAFT_POSITIONS] = [-0.12, -0.38, -0.42, -0.42, -0.38, -0.38, -0.48];
/// How far one judged proposal moves the bias of its request.
const BIAS_LEARNING: f32 = 0.05;
const MAX_BIAS: f32 = 1.5;

/// How well the model agrees with the drafter on one request.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Acceptance {
    bias: f32,
}

impl Acceptance {
    fn chance(self, position: usize, probability: f32) -> f32 {
        logistic(
            SLOPE * logit(probability) + INTERCEPTS[position.min(DRAFT_POSITIONS - 1)] + self.bias,
        )
    }

    /// The chance that the model accepts each proposal and all before it.
    pub fn chances(self, chain: &[Proposal]) -> Vec<f32> {
        let mut all = 1.0;
        chain
            .iter()
            .enumerate()
            .map(|(position, proposal)| {
                all *= self.chance(position, proposal.probability);
                all
            })
            .collect()
    }

    /// Learns from what the model wrote, `tokens`, where the drafter proposed `chain` and `from` of its tokens were right
    /// before. That judges the proposals up to the first wrong one, verified or not. Returns how many are right by now,
    /// and whether a wrong one ended it.
    pub fn observe(&mut self, chain: &[Proposal], from: usize, tokens: &[u32]) -> (usize, bool) {
        let mut right = from;
        for (proposal, token) in chain.iter().skip(from).zip(tokens) {
            let chance = self.chance(right, proposal.probability);
            let outcome = if proposal.token == *token { 1.0 } else { 0.0 };
            self.bias = (self.bias + BIAS_LEARNING * (outcome - chance)).clamp(-MAX_BIAS, MAX_BIAS);
            if proposal.token != *token {
                return (right, true);
            }
            right += 1;
        }
        (right, false)
    }

    /// Text after a pause may be of another kind: forgets half.
    pub(crate) fn fade(&mut self) {
        self.bias *= 0.5;
    }
}

/// Matches are judged apart by their length: 4, 5-7, 8-15, 16-31 and more tokens.
const MATCH_GROUPS: usize = 5;
/// The chance that the model accepts the first token of a copy, and each one after an accepted one.
const COPY_CHANCES: [[f32; 2]; MATCH_GROUPS] = [
    [0.58, 0.80],
    [0.72, 0.81],
    [0.82, 0.86],
    [0.90, 0.94],
    [0.98, 0.99],
];
/// Verified tokens that the table above counts for.
const COPY_PRIOR: f32 = 3.0;
/// Weight of the earlier tokens when one is added.
const COPY_MEMORY: f32 = 0.98;
/// With a draft beside it: `logistic(OWN * logit(chance) + DRAFTER * logit(probability) + OFFSET)`.
const COPY_BESIDE: [f32; 3] = [1.5, 0.47, -0.88];

/// How often the model accepts tokens copied from earlier in the context, on one request.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CopyAcceptance {
    /// Accepted and verified tokens by match group, first and later tokens apart.
    counts: [[(f32, f32); 2]; MATCH_GROUPS],
}

fn match_group(match_len: usize) -> usize {
    match match_len {
        0..=4 => 0,
        5..=7 => 1,
        8..=15 => 2,
        16..=31 => 3,
        _ => 4,
    }
}

impl CopyAcceptance {
    fn chance(&self, match_len: usize, position: usize) -> f32 {
        let (group, later) = (match_group(match_len), position.min(1));
        let (accepted, verified) = self.counts[group][later];
        (accepted + COPY_PRIOR * COPY_CHANCES[group][later]) / (verified + COPY_PRIOR)
    }

    /// The chance that the model accepts each of `len` copied tokens and all before it.
    /// `beside`: the drafter's probabilities of the first of them, if it ran.
    pub fn chances(&self, match_len: usize, len: usize, beside: &[f32]) -> Vec<f32> {
        let [own, drafter, offset] = COPY_BESIDE;
        let mut all = 1.0;
        (0..len)
            .map(|position| {
                let chance = self.chance(match_len, position);
                all *= match beside.get(position) {
                    Some(p) => logistic(own * logit(chance) + drafter * logit(*p) + offset),
                    None => chance,
                };
                all
            })
            .collect()
    }

    /// Learns from a copy of which `judged` tokens were compared with the model's, `accepted` of them right.
    pub fn observe(&mut self, match_len: usize, judged: usize, accepted: usize) {
        for position in 0..judged.min(accepted + 1) {
            let (hits, verified) = &mut self.counts[match_group(match_len)][position.min(1)];
            // Older tokens fade, so that a request can change from copying to writing.
            *hits = *hits * COPY_MEMORY + if position < accepted { 1.0 } else { 0.0 };
            *verified = *verified * COPY_MEMORY + 1.0;
        }
    }
}

/// Drafts that do not pay may cost a request this share of its time, and so many milliseconds before that, which the lanes
/// of a step divide, as each of them waits for the drafts of all. It can save up `LOSS_SAVED` for a change of text.
const LOSS_SHARE: f32 = 0.01;
const LOSS_AT_START: f32 = 24.0;
const LOSS_SAVED: f32 = 60.0;
/// A request that has lost this much against plain steps drafts no more until it has earned it back, whatever its drafts
/// promise. The lanes of a step divide this too.
const LOSS_LIMIT: f32 = 50.0;
const LONGEST_PAUSE: u32 = 64;
pub(crate) const KEPT_DRAFTS: usize = 12;
/// Drafts older than this many steps say nothing about the next one.
const STALE_STEPS: u32 = 4;

/// What the latest drafts of a request promised, and what its drafts have won and lost.
#[derive(Debug, Clone, PartialEq)]
pub struct Outlook {
    /// The chances of the latest drafts, newest last.
    drafts: Vec<Vec<f32>>,
    /// Milliseconds won so far, by the tokens to expect of each step and by those it brought.
    expected_ms: f32,
    won_ms: f32,
    waited: u32,
    pause: u32,
}

impl Default for Outlook {
    fn default() -> Self {
        Self {
            drafts: Vec::new(),
            expected_ms: LOSS_AT_START,
            won_ms: 0.0,
            waited: 0,
            pause: 0,
        }
    }
}

impl Outlook {
    pub fn drafts(&self) -> &[Vec<f32>] {
        &self.drafts
    }

    /// Steps since the last draft.
    pub fn waited(&self) -> u32 {
        self.waited
    }

    /// Whether the latest draft promised a gain.
    pub(crate) fn pays(&self) -> bool {
        self.pause == 0 && !self.drafts.is_empty()
    }

    /// Whether its drafts have brought more than they cost so far.
    pub(crate) fn wins(&self) -> bool {
        self.won_ms > 0.0
    }

    /// Whether the next step, one of `lanes` lanes, may draft if the latest drafts promise a gain.
    pub(crate) fn may_draft(&self, lanes: u32) -> bool {
        self.won_ms > -LOSS_LIMIT / as_f32(lanes)
    }

    /// Whether it is time to draft although the latest drafts, if any, promise none.
    pub(crate) fn may_try(&self, draft_ms: f32, lanes: u32) -> bool {
        let others = LOSS_AT_START * (1.0 - as_f32(lanes).recip());
        self.may_draft(lanes) && self.waited >= self.pause && self.expected_ms - others >= draft_ms
    }

    /// A draft ran and its best proposals have `chances`. Returns whether it is the first after a pause.
    pub(crate) fn add(&mut self, chances: Vec<f32>, pays: bool) -> bool {
        let fresh = self.waited > STALE_STEPS;
        if fresh {
            self.drafts.clear();
        }
        if self.drafts.len() == KEPT_DRAFTS {
            let _ = self.drafts.remove(0);
        }
        self.drafts.push(chances);
        self.waited = 0;
        self.pause = if pays {
            0
        } else {
            (self.pause * 2).clamp(1, LONGEST_PAUSE)
        };
        fresh
    }

    /// The latest draft was right further than it was verified, so far that it would have paid: no reason to wait. A lane
    /// that waits only for its turn keeps what its drafts promise.
    pub(crate) fn reconsider(&mut self) {
        if self.pause > 0 {
            self.drafts.clear();
            self.pause = 0;
        }
    }

    /// The lane's share of a step was `ms`. Its proposals won `expected_ms` by their chances, and `won_ms` in fact.
    /// `waits`: it ran no drafter, though it might have.
    pub(crate) fn settle(&mut self, waits: bool, ms: f32, expected_ms: f32, won_ms: f32) {
        let earned = LOSS_SHARE * ms;
        self.expected_ms = (self.expected_ms + expected_ms + earned).min(LOSS_SAVED);
        self.won_ms = (self.won_ms + won_ms + earned).min(LOSS_SAVED);
        if waits {
            self.waited = self.waited.saturating_add(1);
        }
    }
}
