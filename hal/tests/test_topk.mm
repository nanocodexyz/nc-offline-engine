// Unit test for temperature > 0 token selection: the logits_topk64 GPU path and the CPU sampler.
// No model needed. Includes the engine source so it exercises the exact encode and sampling code
// the server runs, not a copy.
//
//   make -C hal test-topk                       # correctness + time budget
//   hal/build/test_topk <metallib> --bench      # timings only
#include "../src/qwen4_engine.mm"

#include <functional>
#include <random>
#include <set>

using namespace q4hal;

namespace {

constexpr uint32_t kVocab = 248320u;    // Qwen4-35B-A3B
constexpr uint32_t kMaxVocab = 262144u; // buf_argmax_part holds 4096 blocks of 64 tokens per row
constexpr uint32_t kNoToken = 0xFFFFFFFFu;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// Time budget. Sampled decode must stay within 10% of greedy. One greedy step takes 16 ms at one
// stream (61 tok/s) and 62 ms at eight (16 tok/s each), so the whole allowance is 1.6 ms and 6.2 ms.
// Sampling also gives up the pruned LM head at M <= 2, so top-64 may use at most half: 0.8 ms at
// any M (rows run on separate GPU cores, so eight rows should cost about the same as one).
constexpr double kBudgetMs = 0.8;

int g_failures = 0;

void fail(const std::string &msg) {
    if (++g_failures <= 20) printf("FAIL %s\n", msg.c_str());
}

struct Gpu {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    Pipelines pso;
    id<MTLBuffer> logits = nil, scratch = nil, out = nil;

    bool init(const char *metallib) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("no Metal device\n"); return false; }
        queue = [dev newCommandQueue];
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&e];
        if (!lib) { printf("cannot load %s: %s\n", metallib, e.localizedDescription.UTF8String); return false; }
        const auto load = [&](NSString *name, id<MTLComputePipelineState> __strong &dst) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (fn) dst = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!dst) printf("missing kernel %s\n", name.UTF8String);
            return dst != nil;
        };
        if (!load(@"logits_topk_blocks", pso.logits_topk_blocks) || !load(@"logits_topk64", pso.logits_topk64)) return false;
        // Same sizes as the engine's buffers, plus one guard row on the output.
        logits = [dev newBufferWithLength:sizeof(float) * Q4_MAX_SPEC * kMaxVocab options:MTLResourceStorageModeShared];
        scratch = [dev newBufferWithLength:sizeof(Q4ArgmaxPair) * Q4_MAX_SPEC * 4096u options:MTLResourceStorageModePrivate];
        out = [dev newBufferWithLength:sizeof(Q4TopKCandidate) * (Q4_MAX_SPEC + 1u) * 64u options:MTLResourceStorageModeShared];
        return logits && scratch && out;
    }

    // Runs top-64 "reps" times in one command buffer and returns GPU milliseconds per run.
    double run(uint32_t M, uint32_t vocab, uint32_t reps = 1) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t i = 0; i < reps; ++i) encode_logits_topk64(enc, pso, logits, scratch, out, M, vocab);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fail(std::string("command buffer: ") + cb.error.localizedDescription.UTF8String);
            }
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 / reps;
        }
    }
};

// Reference: higher logit first, then lower token id. -0 equals +0, -inf is an ordinary (worst)
// logit, NaN is never a candidate. Missing entries are {-inf, kNoToken}.
std::vector<Q4TopKCandidate> reference(const float *row, uint32_t vocab) {
    std::vector<Q4TopKCandidate> c;
    c.reserve(vocab);
    for (uint32_t i = 0; i < vocab; ++i) {
        if (!std::isnan(row[i])) c.push_back({row[i], i});
    }
    const size_t k = std::min<size_t>(64, c.size());
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [](const auto &a, const auto &b) {
        return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id);
    });
    c.resize(k);
    c.resize(64, Q4TopKCandidate{-kInf, kNoToken});
    return c;
}

using Rng = std::mt19937;
struct Pattern {
    const char *name;
    std::function<void(float *, uint32_t, Rng &)> fill;
};

std::vector<Pattern> patterns() {
    const auto normal = [](float *v, uint32_t n, Rng &r) {
        std::normal_distribution<float> d(0.0f, 3.0f);
        for (uint32_t i = 0; i < n; ++i) v[i] = d(r);
    };
    const auto sprinkle = [](float *v, uint32_t n, Rng &r, uint32_t count, float x) {
        for (uint32_t i = 0; i < count; ++i) v[r() % n] = x;
    };
    return {
        {"random", normal},
        {"tied (0.25 steps)", [=](float *v, uint32_t n, Rng &r) {
             normal(v, n, r);
             for (uint32_t i = 0; i < n; ++i) v[i] = std::round(v[i] * 4.0f) / 4.0f; }},
        {"two values", [](float *v, uint32_t n, Rng &r) {
             for (uint32_t i = 0; i < n; ++i) v[i] = (r() % 5000u == 0u) ? 1.0f : 0.0f; }},
        {"all equal", [](float *v, uint32_t n, Rng &) { std::fill(v, v + n, -2.5f); }},
        {"ascending", [](float *v, uint32_t n, Rng &) { for (uint32_t i = 0; i < n; ++i) v[i] = 0.001f * i - 100.0f; }},
        {"descending", [](float *v, uint32_t n, Rng &) { for (uint32_t i = 0; i < n; ++i) v[i] = 100.0f - 0.001f * i; }},
        {"best 64 in one block", [=](float *v, uint32_t n, Rng &r) {
             normal(v, n, r);
             const uint32_t b = (r() % std::max(1u, n / 64u)) * 64u;
             for (uint32_t i = b; i < std::min(n, b + 64u); ++i) v[i] = 50.0f + float(r() % 40u); }},
        {"best 64 in last tokens", [=](float *v, uint32_t n, Rng &r) {
             normal(v, n, r);
             for (uint32_t i = n > 64u ? n - 64u : 0u; i < n; ++i) v[i] = 50.0f; }},
        {"all -inf", [](float *v, uint32_t n, Rng &) { std::fill(v, v + n, -kInf); }},
        {"10 finite, rest -inf", [=](float *v, uint32_t n, Rng &r) {
             std::fill(v, v + n, -kInf);
             for (uint32_t i = 0; i < 10u; ++i) v[r() % n] = float(i % 4u); }},
        {"all negative", [](float *v, uint32_t n, Rng &r) { for (uint32_t i = 0; i < n; ++i) v[i] = -1.0f - float(r() % 100000u); }},
        {"signed zeros", [](float *v, uint32_t n, Rng &r) {
             for (uint32_t i = 0; i < n; ++i) v[i] = (r() & 1u) ? 0.0f : -0.0f; }},
        {"+inf and huge", [=](float *v, uint32_t n, Rng &r) {
             normal(v, n, r);
             sprinkle(v, n, r, 20, kInf);
             sprinkle(v, n, r, 20, 3.4e38f);
             sprinkle(v, n, r, 20, -3.4e38f); }},
        {"some NaN", [=](float *v, uint32_t n, Rng &r) {
             normal(v, n, r);
             sprinkle(v, n, r, n / 3u + 1u, kNaN);
             sprinkle(v, n, r, 20, -kNaN); }},
        {"all NaN but 5", [=](float *v, uint32_t n, Rng &r) {
             std::fill(v, v + n, kNaN);
             sprinkle(v, n, r, 5, 1.0f); }},
        {"all NaN", [](float *v, uint32_t n, Rng &) { std::fill(v, v + n, kNaN); }},
    };
}

// Rows of one batch get consecutive patterns, so a row that reads its neighbour's data is caught.
void check_topk(Gpu &g, uint32_t M, uint32_t vocab, uint32_t first, Rng &rng) {
    static const std::vector<Pattern> pats = patterns();
    auto *lg = static_cast<float *>(g.logits.contents);
    auto *out = static_cast<Q4TopKCandidate *>(g.out.contents);
    for (uint32_t m = 0; m < M; ++m) pats[(first + m) % pats.size()].fill(lg + size_t(m) * vocab, vocab, rng);
    std::memset(out, 0xA5, g.out.length);
    g.run(M, vocab);
    for (uint32_t m = 0; m < M; ++m) {
        const auto want = reference(lg + size_t(m) * vocab, vocab);
        const Q4TopKCandidate *got = out + m * 64u;
        for (uint32_t k = 0; k < 64u; ++k) {
            if (got[k].token_id == want[k].token_id && got[k].logit == want[k].logit) continue;
            char b[256];
            snprintf(b, sizeof b, "topk M=%u vocab=%u row=%u [%s] k=%u: got (%g, %u) want (%g, %u)", M, vocab, m,
                     pats[(first + m) % pats.size()].name, k, got[k].logit, got[k].token_id, want[k].logit, want[k].token_id);
            fail(b);
            break;
        }
    }
    const auto *guard = reinterpret_cast<const uint8_t *>(out + M * 64u);
    for (size_t i = 0; i < 64u * sizeof(Q4TopKCandidate); ++i) {
        if (guard[i] != 0xA5) { fail("topk wrote past row M-1 at M=" + std::to_string(M)); break; }
    }
}

void test_topk(Gpu &g) {
    Rng rng(1);
    const uint32_t n_pat = static_cast<uint32_t>(patterns().size());
    int cases = 0;
    for (uint32_t M = 1; M <= Q4_MAX_SPEC; ++M) {
        for (uint32_t first = 0; first < n_pat; first += std::max(1u, M / 2u), ++cases) check_topk(g, M, kVocab, first, rng);
    }
    for (uint32_t vocab : {1u, 5u, 63u, 64u, 65u, 127u, 1000u, 4096u, 4097u, 16385u, kVocab - 1u, kVocab + 1u, kMaxVocab - 63u, kMaxVocab}) {
        for (uint32_t first = 0; first < n_pat; first += 3u, ++cases) check_topk(g, 3u, vocab, first, rng);
    }
    printf("topk: %d batches compared with the CPU reference\n", cases);
}

// Best of many: other GPU work on the machine can only make a run slower.
double best_ms(Gpu &g, uint32_t M, uint32_t samples, uint32_t reps) {
    double best = 1e9;
    for (uint32_t i = 0; i < samples; ++i) best = std::min(best, g.run(M, kVocab, reps));
    return best;
}

void test_speed(Gpu &g, bool enforce) {
    Rng rng(2);
    // "all equal" is the worst case for tie handling, "random" the normal one.
    for (const char *name : {"random", "all equal"}) {
        for (const Pattern &p : patterns()) {
            if (std::strcmp(p.name, name) != 0) continue;
            for (uint32_t m = 0; m < Q4_MAX_SPEC; ++m) p.fill(static_cast<float *>(g.logits.contents) + size_t(m) * kVocab, kVocab, rng);
        }
        for (uint32_t M : {1u, 2u, 4u, 8u, 9u}) {
            double ms = best_ms(g, M, 3, 1);
            if (ms < 10.0) ms = best_ms(g, M, 30, 8);
            printf("speed: M=%u %-9s %8.3f ms (budget %.1f)\n", M, name, ms, kBudgetMs);
            if (enforce && ms > kBudgetMs) {
                char b[128];
                snprintf(b, sizeof b, "speed M=%u [%s]: %.3f ms is over the %.1f ms budget", M, name, ms, kBudgetMs);
                fail(b);
            }
        }
    }
}

std::vector<Q4TopKCandidate> cands_from(const std::vector<float> &l) {
    std::vector<Q4TopKCandidate> c(64, Q4TopKCandidate{-kInf, kNoToken});
    for (uint32_t i = 0; i < l.size(); ++i) c[i] = {l[i], 1000u + i};
    return c;
}

uint32_t draw(const std::vector<Q4TopKCandidate> &c, uint32_t top_k, float t, float top_p, uint64_t seed) {
    float top = 0.0f;
    return sample_from_topk64(c.data(), top_k, t, top_p, seed, top);
}

void test_sampler() {
    const auto expect = [](bool ok, const char *what) { if (!ok) fail(std::string("sampler: ") + what); };
    const auto distinct = [](const std::vector<Q4TopKCandidate> &c, uint32_t top_k, float t, float top_p) {
        std::set<uint32_t> s;
        for (uint32_t i = 0; i < 20000u; ++i) s.insert(draw(c, top_k, t, top_p, 7919ull * i));
        return s;
    };
    const auto flat = cands_from(std::vector<float>(64, 1.0f));
    expect(distinct(flat, 0, 1.0f, 1.0f).size() == 64, "top_k=0 must use all 64 candidates");
    expect(distinct(flat, 1000, 1.0f, 1.0f).size() == 64, "top_k>64 must use all 64 candidates");
    expect(distinct(flat, 5, 1.0f, 1.0f).size() == 5, "top_k=5 must use 5 candidates");
    expect(distinct(flat, 1, 1.0f, 1.0f).size() == 1, "top_k=1 must be greedy");
    expect(distinct(flat, 0, 1.0f, 0.25f).size() == 16, "top_p=0.25 of a flat 64 must keep 16");
    expect(distinct(flat, 0, 1.0f, 1e-6f).size() == 1, "tiny top_p must keep the best token");
    const auto two = cands_from({2.0f, 1.0f});
    for (float t : {0.0f, 1e-3f, 1e-30f, 1e-40f}) {
        expect(distinct(two, 0, t, 1.0f) == std::set<uint32_t>{1000u}, "tiny temperature must be greedy");
    }
    expect(distinct(two, 0, 1.0f, 1.0f) == std::set<uint32_t>({1000u, 1001u}), "padding must never be sampled");
    expect(draw(cands_from({kInf, 1.0f}), 0, 1.0f, 1.0f, 3) == 1000u, "+inf must win");
    expect(draw(cands_from({-kInf, -kInf}), 0, 1.0f, 1.0f, 3) == 1000u, "all -inf must fall back to the first");

    // Probabilities 1/2, 1/4, 1/8, 1/8 over one lane's consecutive positions.
    q4_decode_lane_t lane{};
    lane.rng_seed = 0;
    const auto skew = cands_from({std::log(4.0f), std::log(2.0f), 0.0f, 0.0f});
    const uint32_t n = 200000u;
    double hist[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < n; ++i) { lane.pos = i; hist[draw(skew, 0, 1.0f, 1.0f, decode_sample_seed(lane, 0)) - 1000u] += 1.0; }
    const double want[4] = {0.5, 0.25, 0.125, 0.125};
    for (int i = 0; i < 4; ++i) {
        if (std::fabs(hist[i] / n - want[i]) > 0.005) fail("sampler: token " + std::to_string(i) + " drawn with frequency " + std::to_string(hist[i] / n));
    }
}

// Every token of a request, and every request, needs its own independent random number.
void test_seeds() {
    const uint32_t P = 137u;
    q4_prefill_req_t pf{};
    pf.start_pos = 100u; pf.n_tokens = P - 100u; pf.rng_seed = 42u;
    q4_decode_lane_t ln{};
    ln.rng_seed = 42u;
    // Prompt of P tokens: prefill samples token P, then the first decode step (pos = P) samples P + 1.
    std::set<uint64_t> seeds{prefill_sample_seed(pf)};
    for (uint32_t i = 0; i < 1000u; ++i) { ln.pos = P + i; seeds.insert(decode_sample_seed(ln, 0)); }
    if (seeds.size() != 1001u) fail("seeds: 1001 sampled tokens share " + std::to_string(seeds.size()) + " seeds");
    ln.pos = P;
    const uint64_t row3 = decode_sample_seed(ln, 3);
    ln.pos = P + 3u;
    if (row3 != decode_sample_seed(ln, 0)) fail("seeds: a speculative row must sample like the plain step at its position");

    // u[s][p]: the random number of request seed s at position p, read back through a flat distribution.
    const auto flat = cands_from(std::vector<float>(64, 0.0f));
    const uint32_t n = 20000u;
    const auto series = [&](uint64_t seed, uint32_t shift) {
        std::vector<double> u(n);
        for (uint32_t i = 0; i < n; ++i) {
            ln.rng_seed = seed; ln.pos = i + shift;
            u[i] = draw(flat, 0, 1.0f, 1.0f, decode_sample_seed(ln, 0)) - 1000u;
        }
        return u;
    };
    const auto corr = [&](const std::vector<double> &a, const std::vector<double> &b) {
        double ma = 0, mb = 0, ab = 0, aa = 0, bb = 0;
        for (uint32_t i = 0; i < n; ++i) { ma += a[i] / n; mb += b[i] / n; }
        for (uint32_t i = 0; i < n; ++i) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); }
        return ab / std::sqrt(aa * bb);
    };
    // 5 sigma for n independent pairs is 0.035.
    const auto indep = [&](const char *what, const std::vector<double> &a, const std::vector<double> &b) {
        const double c = corr(a, b);
        printf("seeds: correlation %+.3f  %s\n", c, what);
        if (std::fabs(c) > 0.035) fail(std::string("seeds: not independent: ") + what);
    };
    const auto a = series(0, 0);
    indep("token i and i+1 of one request", a, series(0, 1));
    indep("token i and i+2 of one request", a, series(0, 2));
    indep("requests with seeds 0 and 1, same position", a, series(1, 0));
    indep("seed 0 one position ahead of seed 1", series(0, 1), series(1, 0));
}

} // namespace

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) { printf("usage: test_topk <qwen4.metallib> [--bench]\n"); return 2; }
    const bool bench = argc > 2 && std::strcmp(argv[2], "--bench") == 0;
    Gpu g;
    if (!g.init(argv[1])) return 2;
    if (!bench) {
        test_sampler();
        test_seeds();
        test_topk(g);
    }
    test_speed(g, !bench);
    printf(g_failures ? "test_topk: %d FAILURES\n" : "test_topk: OK\n", g_failures);
    return g_failures ? 1 : 0;
}
