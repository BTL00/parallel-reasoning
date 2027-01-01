// Intent: evaluate a fork-join token tree in llama.cpp without decoding anything twice, and dump the logits for a comparison with HF.
// Constraints: CPU only (only ggml-cpu.dll is loaded, no offload); unified KV cache; the join uses only llama_memory_seq_cp/seq_rm.
//   Tree file: lines "P n t..", "B n t..", "M n t.."; consecutive B lines form one fork, M continues on sequence 0 after the join.
// Boundary conditions: bad arguments, an unreadable tree, or a failed decode return 1; every token is submitted exactly once
//   and the count is printed so that the caller can check it.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

struct segment { char kind; int first; std::vector<llama_token> toks; }; // first = index in the concatenated token list
struct item    { llama_token id; llama_pos pos; llama_seq_id seq; int row; }; // row = concatenated index

// Intent: read the tree file. Constraints: segments keep file order. Boundary conditions: returns an empty list on a malformed file.
static std::vector<segment> read_tree(const char * path, int & total) {
    std::vector<segment> res;
    std::ifstream f(path);
    std::string kind;
    int n = 0;
    total = 0;
    while (f >> kind >> n) {
        segment s{ kind[0], total, std::vector<llama_token>(n > 0 ? n : 0) };
        for (auto & t : s.toks) {
            f >> t;
        }
        if (!f || n <= 0 || std::string("PBM").find(kind) == std::string::npos) {
            return {};
        }
        total += n;
        res.push_back(s);
    }
    if (!res.empty() && res[0].kind != 'P') {
        return {};
    }
    return res;
}

// Intent: decode items and collect the logits of each. Constraints: owns the output table and the submitted-token counter.
// Boundary conditions: an empty list is a no-op; a decode error exits with 1, there is no partial result.
class recorder {
public:
    recorder(llama_context * ctx, int n_vocab, int n_rows) : ctx(ctx), batch(llama_batch_ext_init(ctx)), n_vocab(n_vocab), rows((size_t) n_vocab * n_rows) {}
    ~recorder() { llama_batch_ext_free(batch); }

    void decode(const std::vector<item> & items) {
        if (items.empty()) {
            return;
        }
        llama_batch_ext_clear(batch);
        for (const auto & it : items) {
            const int i = llama_batch_ext_add_token(batch, it.seq, it.id);
            if (i < 0 || !llama_batch_ext_set_pos(batch, i, &it.pos) || !llama_batch_ext_set_output_logits(batch, i, true)) {
                std::fprintf(stderr, "batch error %d\n", i);
                std::exit(1);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "decode failed\n");
            std::exit(1);
        }
        for (size_t i = 0; i < items.size(); ++i) {
            const float * l = llama_get_logits_ith(ctx, (int) i);
            std::copy(l, l + n_vocab, rows.begin() + (size_t) items[i].row * n_vocab);
        }
        submitted += (int) items.size();
        n_batches++;
    }

    bool save(const char * path) const {
        std::ofstream o(path, std::ios::binary);
        o.write((const char *) rows.data(), (std::streamsize) (rows.size() * sizeof(float)));
        return (bool) o;
    }

    int submitted = 0;
    int n_batches = 0;

private:
    llama_context   * ctx;
    llama_batch_ext * batch;
    int n_vocab;
    std::vector<float> rows;
};

// Intent: decode one segment on one sequence, `chunk` tokens per batch. Constraints: positions are consecutive from `pos`.
// Boundary conditions: chunk larger than the segment gives one batch. Returns the next position.
static llama_pos run_line(recorder & rec, const segment & s, llama_seq_id seq, llama_pos pos, int chunk) {
    for (size_t at = 0; at < s.toks.size(); at += chunk) {
        std::vector<item> items;
        for (size_t i = at; i < std::min(s.toks.size(), at + chunk); ++i) {
            items.push_back({ s.toks[i], pos++, seq, s.first + (int) i });
        }
        rec.decode(items);
    }
    return pos;
}

// Intent: fork, decode the branches interleaved in shared batches, join by sharing cells.
// Constraints: sequences 1..n are free before and after; sequence 0 holds [0, P). Boundary conditions: branches of different length just stop early.
//   Returns max(branch ends) + 1, the position of the continuation.
static llama_pos run_fork(recorder & rec, llama_memory_t mem, const std::vector<segment> & br, llama_pos P, int chunk) {
    size_t longest = 0;
    for (size_t b = 0; b < br.size(); ++b) {
        llama_memory_seq_cp(mem, 0, (llama_seq_id) b + 1, 0, P);
        longest = std::max(longest, br[b].toks.size());
    }
    for (size_t at = 0; at < longest; at += chunk) {
        std::vector<item> items;
        for (size_t i = at; i < at + chunk; ++i) {          // token-wise round robin over the branches
            for (size_t b = 0; b < br.size(); ++b) {
                if (i < br[b].toks.size()) {
                    items.push_back({ br[b].toks[i], P + (llama_pos) i, (llama_seq_id) b + 1, br[b].first + (int) i });
                }
            }
        }
        rec.decode(items);
    }
    for (size_t b = 0; b < br.size(); ++b) {
        llama_memory_seq_cp(mem, (llama_seq_id) b + 1, 0, P, -1);
        llama_memory_seq_rm(mem, (llama_seq_id) b + 1, -1, -1);
    }
    std::printf("join: P=%d pos_max(0)=%d expected=%d\n", P, llama_memory_seq_pos_max(mem, 0), P + (int) longest - 1);
    return P + (llama_pos) longest;
}

// Intent: command line entry. Constraints: usage model tree out mode(tree|plain) chunk kv(f32|f16) flash(0|1).
// Boundary conditions: returns 1 on any error; "plain" decodes the concatenation causally as the noise floor.
int main(int argc, char ** argv) {
    if (argc != 8 || std::atoi(argv[5]) <= 0) {
        std::fprintf(stderr, "usage: model tree out tree|plain chunk f32|f16 flash\n");
        return 1;
    }
    const bool plain = std::string(argv[4]) == "plain";
    const int  chunk = std::atoi(argv[5]);
    int total = 0;
    const auto segs = read_tree(argv[2], total);
    if (segs.empty()) {
        std::fprintf(stderr, "bad tree\n");
        return 1;
    }
    llama_backend_init();
    if (!ggml_backend_load(FJ_CPU_DLL)) { // only the CPU backend, the CUDA DLL is never loaded
        std::fprintf(stderr, "no CPU backend\n");
        return 1;
    }
    ggml_backend_dev_t none[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = none;
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_seq_max = 8;
    cp.kv_unified = true;
    cp.offload_kqv = cp.op_offload = false;
    cp.n_threads = cp.n_threads_batch = 10;
    cp.type_k = cp.type_v = std::string(argv[6]) == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.flash_attn_type = std::atoi(argv[7]) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = model ? llama_init_from_model(model, cp) : nullptr;
    if (!ctx) {
        return 1;
    }
    bool ok;
    {
        recorder rec(ctx, llama_vocab_n_tokens(llama_model_get_vocab(model)), total);
        llama_pos pos = 0;
        for (size_t i = 0; i < segs.size();) {
            if (plain || segs[i].kind != 'B') {
                pos = run_line(rec, segs[i], 0, pos, segs[i].kind == 'P' ? 512 : chunk);
                ++i;
                continue;
            }
            std::vector<segment> br;
            for (; i < segs.size() && segs[i].kind == 'B'; ++i) {
                br.push_back(segs[i]);
            }
            if (br.size() > 7) {
                return 1;
            }
            pos = run_fork(rec, llama_get_memory(ctx), br, pos, chunk);
        }
        std::printf("tokens=%d submitted=%d batches=%d last_pos=%d devices=%zu\n", total, rec.submitted, rec.n_batches, pos - 1, ggml_backend_dev_count());
        ok = rec.submitted == total && rec.save(argv[3]);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
