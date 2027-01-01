// Intent: show whether llama_memory_seq_cp keeps a pending partial rollback of a recurrent or hybrid model. Usage: test-seq-cp-rollback <model.gguf> [n_gpu_layers]
// Constraints: public API only; the reference decodes the same tokens without any rollback in one more sequence; prints the largest logit difference of the source and of the copy.
// Boundary conditions: a model without bounded rollback gives rc 2 (nothing to test); a failed decode or rollback gives rc 1; a difference above 1.0 gives rc 3.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

// Intent: decode tokens of one sequence, logits only for the last one. Constraints: positions run from pos. Boundary conditions: an error ends the program with rc 1.
static std::vector<float> decode(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos, llama_seq_id seq) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i]; b.pos[i] = pos + (llama_pos) i; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = i + 1 == toks.size();
    }
    b.n_tokens = (int32_t) toks.size();
    if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); }
    const float * l = llama_get_logits_ith(ctx, b.n_tokens - 1);
    std::vector<float> res(l, l + llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    llama_batch_free(b);
    return res;
}

// Intent: largest absolute difference. Constraints: same size. Boundary conditions: empty input gives 0.
static float diff(const std::vector<float> & a, const std::vector<float> & b) {
    float d = 0;
    for (size_t i = 0; i < a.size(); ++i) { d = std::max(d, std::fabs(a[i] - b[i])); }
    return d;
}

// Intent: run the check for every rollback depth, with the copy or the source decoding first. Constraints: see the header. Boundary conditions: see the header.
int main(int argc, char ** argv) {
    if (argc < 2) { return 1; }
    ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = argc > 2 ? atoi(argv[2]) : 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    auto cp = llama_context_default_params(); cp.n_ctx = 512; cp.n_seq_max = 3; cp.kv_unified = true; cp.n_rs_seq = 3;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { return 1; }
    if (llama_n_rs_seq(ctx) == 0) { printf("this model has no bounded rollback\n"); return 2; }
    llama_memory_t mem = llama_get_memory(ctx);
    const char * text = "The capital of France is Paris. The capital of Italy is";
    std::vector<llama_token> t(64); t.resize(llama_tokenize(llama_model_get_vocab(model), text, 55, t.data(), 64, true, false));
    const std::vector<llama_token> next = { t[1], t[2], t[3], t[4] }, probe = { t[5] };
    const llama_pos n = (llama_pos) t.size(); float worst = 0;
    for (int back = 0; back <= 3; ++back) {
        for (int first = 0; first < 2; ++first) {
            llama_memory_clear(mem, true);
            decode(ctx, t, 0, 0); decode(ctx, next, n, 0);
            if (back > 0 && !llama_memory_seq_rm(mem, 0, n + 4 - back, -1)) { fprintf(stderr, "rollback of %d failed\n", back); return 1; }
            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            const auto a = decode(ctx, probe, n + 4 - back, first), b = decode(ctx, probe, n + 4 - back, 1 - first);
            llama_memory_seq_rm(mem, 0, -1, -1); llama_memory_seq_rm(mem, 1, -1, -1);
            decode(ctx, t, 0, 2);
            if (back < 4) { decode(ctx, std::vector<llama_token>(next.begin(), next.end() - back), n, 2); }
            const auto ref = decode(ctx, probe, n + 4 - back, 2);
            const float ds = diff(first ? b : a, ref), dc = diff(first ? a : b, ref);
            printf("rollback %d, %s first: source differs by %.4f, copy by %.4f\n", back, first ? "copy" : "source", ds, dc);
            worst = std::max({ worst, ds, dc });
        }
    }
    llama_free(ctx); llama_model_free(model);
    return worst > 1.0f ? 3 : 0;
}
