// Multi-sequence (--parallel N) decode correctness test.
//
// Companion to test-thread-safety.cpp, which runs one sequence per context in
// separate threads. THIS test does the thing that file does not: multiple
// sequences sharing ONE context (n_seq_max >= 2, non-unified KV) — the
// --parallel N multi-seq path (the DeepSeek-V4 per-stream compressed/dense
// attention added on the `multiseq` branch).
//
// Invariant under test: a sequence's decode logits are IDENTICAL whether that
// sequence is decoded solo or concurrently alongside a second, independent
// sequence in the same batch. If the per-stream loop leaks state across streams
// (wrong SWA-mask slice, wrong dsv4 cache slot, wrong recurrent-state cell),
// seq 0's logits shift when seq 1 rides along -> this test fails.
//
// Design note on prefill: the fork's hybrid memory uses split_equal, so a batch
// carrying two multi-token prompts at once would form ONE equal-seq ubatch with
// n_seq_tokens>1 — a multi-token multi-seq PREFILL, which the per-stream loop
// deliberately does not support (it is unreachable under --parallel, where
// prefill runs single-seq and only *decode* co-batches sequences). So we prefill
// each sequence separately (single-seq ubatches), then issue ONE concurrent
// DECODE step (n_seqs=2, n_seq_tokens=1) — exactly what exercises the per-stream
// loop — and compare seq 0's decode logits against the solo run.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include "llama.h"
#include "arg.h"
#include "common.h"
#include "log.h"

static int argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

// Decode a prompt as a single sequence (seq_id), logits on the last token only.
// Returns the batch index of that last token (for llama_get_logits_ith), or -1
// on failure.
static int prefill_seq(llama_context * ctx, const std::vector<llama_token> & toks, llama_seq_id seq_id) {
    llama_batch batch = llama_batch_init((int32_t) toks.size(), 0, 1);
    common_batch_clear(batch);
    int last_idx = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
        const bool is_last = (i + 1 == toks.size());
        common_batch_add(batch, toks[i], (llama_pos) i, { seq_id }, is_last);
        if (is_last) last_idx = batch.n_tokens - 1;
    }
    const int ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return ret == 0 ? last_idx : -1;
}

// Run one measurement: fresh context, prefill A as seq 0 (and, when B is
// non-null, prefill B as seq 1), then a single decode step. In the concurrent
// case the decode step carries BOTH sequences' next token in one batch. Returns
// seq 0's decode-step logits (a copy). `next_a` is passed in so seq 0 decodes
// the SAME token in both the solo and concurrent runs (apples to apples).
static std::vector<float> run_case(
        llama_model                    * model,
        const llama_context_params     & cparams,
        const std::vector<llama_token> & tok_a,
        const std::vector<llama_token> * tok_b,   // null => solo
        int                              n_vocab,
        llama_token                    & next_a_io) {   // in/out: seq-0 next token
    std::vector<float> out;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        LOG_ERR("%s: failed to create context\n", __func__);
        return out;
    }

    // --- prefill seq 0 (single-seq ubatch) ---
    const int a_last = prefill_seq(ctx, tok_a, /*seq_id=*/0);
    if (a_last < 0) {
        LOG_ERR("%s: prefill of seq 0 failed\n", __func__);
        llama_free(ctx);
        return out;
    }
    // Determine seq 0's next token from A's own last-prefill logits, ONCE, so
    // both runs feed seq 0 the identical decode input.
    if (next_a_io < 0) {
        const float * la = llama_get_logits_ith(ctx, a_last);
        if (la == nullptr) {
            LOG_ERR("%s: null prefill logits (seq 0)\n", __func__);
            llama_free(ctx);
            return out;
        }
        next_a_io = argmax(la, n_vocab);
    }

    llama_token next_b = 0;
    if (tok_b != nullptr) {
        // --- prefill seq 1 (single-seq ubatch) ---
        const int b_last = prefill_seq(ctx, *tok_b, /*seq_id=*/1);
        if (b_last < 0) {
            LOG_ERR("%s: prefill of seq 1 failed\n", __func__);
            llama_free(ctx);
            return out;
        }
        const float * lb = llama_get_logits_ith(ctx, b_last);
        next_b = lb ? argmax(lb, n_vocab) : (llama_token) 0;
    }

    // --- the decode step ---
    // solo: one token (seq 0). concurrent: seq 0 + seq 1 in ONE batch => an
    // n_seqs=2, n_seq_tokens=1 ubatch that drives the per-stream loop.
    llama_batch batch = llama_batch_init(2, 0, 2);
    common_batch_clear(batch);
    common_batch_add(batch, next_a_io, (llama_pos) tok_a.size(), { 0 }, /*logits=*/true);
    const int seq0_idx = batch.n_tokens - 1;  // == 0
    if (tok_b != nullptr) {
        common_batch_add(batch, next_b, (llama_pos) tok_b->size(), { 1 }, /*logits=*/true);
    }
    const int ret = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (ret != 0) {
        LOG_ERR("%s: decode step failed (ret=%d)\n", __func__, ret);
        llama_free(ctx);
        return out;
    }

    const float * lg = llama_get_logits_ith(ctx, seq0_idx);
    if (lg == nullptr) {
        LOG_ERR("%s: null decode logits (seq 0)\n", __func__);
        llama_free(ctx);
        return out;
    }
    out.assign(lg, lg + n_vocab);

    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    common_params params;

    // Defaults; overridable on the command line (-m, -p, -c, -ngl, ...).
    params.prompt   = "The quick brown fox jumps over the lazy dog and then";
    params.n_predict = 1;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("%s\n", common_params_get_system_info(params).c_str());

    auto mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == nullptr) {
        LOG_ERR("%s: failed to load model '%s'\n", __func__, params.model.path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Two independent prompts. They are trimmed to EQUAL token length so the
    // hybrid split can co-batch them (split_equal needs equal per-seq lengths),
    // and so seq 1 is a genuinely different context that must not leak into
    // seq 0.
    const std::string prompt_a = params.prompt;
    const std::string prompt_b = "In a distant galaxy far beyond the reach of any known star chart there";

    std::vector<llama_token> tok_a = common_tokenize(vocab, prompt_a, /*add_special=*/true, /*parse_special=*/true);
    std::vector<llama_token> tok_b = common_tokenize(vocab, prompt_b, /*add_special=*/true, /*parse_special=*/true);
    if (tok_a.size() < 2 || tok_b.size() < 2) {
        LOG_ERR("%s: prompts tokenized too short (a=%zu b=%zu)\n", __func__, tok_a.size(), tok_b.size());
        llama_model_free(model);
        return 1;
    }
    const size_t n_eq = std::min(tok_a.size(), tok_b.size());
    tok_a.resize(n_eq);
    tok_b.resize(n_eq);
    LOG_INF("%s: two sequences, %zu tokens each\n", __func__, n_eq);

    // Force the non-unified, multi-stream KV cache that the per-stream path
    // needs: n_seq_max=2, kv_unified=false (=> n_stream=2, split_equal).
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max  = 2;
    cparams.kv_unified = false;

    // seq 0's decode input token; computed once in the solo run, reused in the
    // concurrent run so both feed seq 0 the identical token.
    llama_token next_a = -1;

    LOG_INF("%s: === solo run (seq 0 alone) ===\n", __func__);
    std::vector<float> l_solo = run_case(model, cparams, tok_a, /*tok_b=*/nullptr, n_vocab, next_a);

    LOG_INF("%s: === concurrent run (seq 0 + seq 1) ===\n", __func__);
    std::vector<float> l_conc = run_case(model, cparams, tok_a, /*tok_b=*/&tok_b, n_vocab, next_a);

    if (l_solo.empty() || l_conc.empty()) {
        LOG_ERR("%s: FAIL — a run did not produce logits\n", __func__);
        llama_model_free(model);
        return 1;
    }

    // --- compare seq 0's decode logits: solo vs concurrent ---
    const int am_solo = argmax(l_solo.data(), n_vocab);
    const int am_conc = argmax(l_conc.data(), n_vocab);

    double max_abs_diff = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        const double a = l_solo[i];
        const double b = l_conc[i];
        max_abs_diff = std::max(max_abs_diff, std::fabs(a - b));
        dot += a * b;
        na  += a * a;
        nb  += b * b;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;

    // Tolerance: same math on the same weights, but the solo path and the
    // per-stream path dispatch different kernels/graph shapes, so allow a small
    // epsilon. Overridable via env DSV4_TEST_EPS. 1e-2 is generous for a 2-bit
    // quant; argmax equality is the hard invariant.
    double eps = 1e-2;
    if (const char * e = getenv("DSV4_TEST_EPS")) {
        eps = atof(e);
    }

    LOG_INF("%s: seq0 next-token fed to decode = %d\n", __func__, next_a);
    LOG_INF("%s: argmax(solo)=%d  argmax(concurrent)=%d\n", __func__, am_solo, am_conc);
    LOG_INF("%s: max_abs_logit_diff=%.6g  cosine_sim=%.8f  eps=%.3g\n",
            __func__, max_abs_diff, cos_sim, eps);

    bool ok = true;
    if (am_solo != am_conc) {
        LOG_ERR("%s: FAIL — argmax differs (solo=%d concurrent=%d): seq 1 contaminated seq 0\n",
                __func__, am_solo, am_conc);
        ok = false;
    }
    if (max_abs_diff > eps) {
        LOG_ERR("%s: FAIL — max abs logit diff %.6g exceeds eps %.3g\n", __func__, max_abs_diff, eps);
        ok = false;
    }

    llama_model_free(model);

    if (!ok) {
        printf("FAIL: parallel-decode equivalence (max_abs_diff=%.6g cos=%.8f)\n", max_abs_diff, cos_sim);
        return 1;
    }
    printf("PASS: seq 0 logits identical solo vs concurrent (max_abs_diff=%.6g cos=%.8f argmax=%d)\n",
           max_abs_diff, cos_sim, am_solo);
    return 0;
}
