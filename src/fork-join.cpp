// Intent: run the reasoning of one request as a tree. The model plans independent steps, the steps are decoded in parallel
//   as separate sequences, and the main thread continues with all of them in its context.
// Constraints: a branch sees the prefix and itself, never its siblings; the main thread does not decode while branches are alive.
//   All branches start at the same position and the main thread continues after the longest one, so for attention-only models
//   the join is llama_memory_seq_cp() on a unified KV cache: nothing is copied or decoded again.
//   Models with recurrent state cannot merge states, there the branch tokens are decoded again on the main thread.
// Boundary conditions: more plans than sequences run in waves; a request at its token limit is stopped and reported as "limit";
//   finished ids in the output file are skipped; a full KV cache ends the longest request as "context"
//   and the others go on.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "fork-join.h"
#include "jsonl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <clocale>
#include <deque>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

// parallel: branches share batches; serial: the same tree, one branch at a time; plain: ordinary decoding without forks
enum fj_mode { FJ_PARALLEL, FJ_SERIAL, FJ_PLAIN };

struct fj_options {
    std::string in, out;
    fj_mode     mode     = FJ_PARALLEL;
    int         lanes    = 1;     // requests at the same time
    int         branches = 8;     // branch sequences per request
    int         limit    = 16384; // generated tokens per request, all branches together
    float       cut      = 0.0f;  // > 0: a branch longer than cut * (longest finished sibling) is closed early
    float       penalty  = -1.0f; // repetition penalty inside branches, < 0: the value of the format
    int         nudge    = 0;     // > 0: ask the model for a plan at the end of a paragraph after this many tokens without a fork
    bool        race     = false; // the first branch that ends the whole answer ends the request (formats with eog_ends)
    bool        refeed   = false; // join by decoding the branch tokens again (always used with recurrent state)
    fork_join_format format;
};

struct thread {
    llama_seq_id seq     = -1;
    int          n_past  = 0;
    int          i_batch = -1;
    int          n_gen   = 0;
    int          plan    = -1;    // index in the plan list of the fork
    bool         live    = false;
    bool         closed  = false; // the end tag is queued, nothing more is sampled
    std::deque<llama_token> feed;
    llama_tokens toks;            // everything decoded since the fork
    std::string  text;
    common_sampler_ptr smpl;
};

struct request {
    std::string  id;
    llama_tokens prompt;
    std::string  prefill; // the part of the prompt that already belongs to the answer, such as an open fork tag
};

struct lane {
    int      req = -1;
    thread   main;
    std::vector<thread>      branches; // slots, reused by later waves
    std::deque<std::string>  waiting;  // plan ids without a slot yet
    std::vector<llama_tokens> done;    // tokens of finished branches in plan order, for the refeed join
    std::vector<std::string> texts;    // texts of the branches in plan order
    int      fork_pos  = 0;
    int      join_pos  = 0;
    int      longest   = 0;            // of all finished branches
    int      longest_own = 0;          // of the branches that ended by themselves, the measure for the cut
    int      n_finished = 0;
    int      n_plans   = 0;
    int      n_gen     = 0;            // all generated tokens
    int      n_critical = 0;           // generated tokens on the longest path
    int      n_forks   = 0;
    int      n_cut     = 0;
    int      n_since   = 0;            // main thread tokens since the start or the last fork
    int      n_nudged  = 0;            // forks that the engine opened
    bool     answered  = false;        // a branch has ended the whole answer
    int      winner    = -1;           // plan of the branch that won the race, its text goes last
    uint64_t step0     = 0;
    int64_t  t0        = 0;
    std::string text;
    bool forked() const { return n_plans > 0; }
};

// Intent: split --fj-* options from the common options.
// Constraints: each option except --fj-refeed and --fj-race takes a value. Boundary conditions: unknown option or missing value returns false.
static bool parse_options(int argc, char ** argv, fj_options & o, std::vector<char *> & rest) {
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--fj-", 0) != 0) {
            rest.push_back(argv[i]);
            continue;
        }
        if (a == "--fj-refeed" || a == "--fj-race") {
            (a == "--fj-race" ? o.race : o.refeed) = true;
            continue;
        }
        if (i + 1 >= argc) {
            return false;
        }
        std::string v = argv[++i];
        if      (a == "--fj-in")       { o.in = v; }
        else if (a == "--fj-out")      { o.out = v; }
        else if (a == "--fj-lanes")    { o.lanes = std::stoi(v); }
        else if (a == "--fj-branches") { o.branches = std::stoi(v); }
        else if (a == "--fj-limit")    { o.limit = std::stoi(v); }
        else if (a == "--fj-cut")      { o.cut = std::stof(v); }
        else if (a == "--fj-nudge")    { o.nudge = std::stoi(v); }
        else if (a == "--fj-penalty")  { o.penalty = std::stof(v); }
        else if (a == "--fj-format")   {
            if (!fork_join_format_by_name(v, o.format)) {
                return false;
            }
            o.refeed = o.refeed || o.format.refeed;
        } else if (a == "--fj-mode") {
            if      (v == "parallel") { o.mode = FJ_PARALLEL; }
            else if (v == "serial")   { o.mode = FJ_SERIAL; }
            else if (v == "plain")    { o.mode = FJ_PLAIN; }
            else                      { return false; }
        } else {
            return false;
        }
    }
    return !o.in.empty() && !o.out.empty() && o.lanes > 0 && o.branches > 0 && o.limit > 0;
}

// Intent: load requests that are not complete in the output file.
// Constraints: prompts are fully rendered; the optional "prefill" must be the end of the prompt. Boundary conditions: malformed lines and empty prompts are skipped.
static std::vector<request> load_requests(const fj_options & o, llama_context * ctx) {
    std::set<std::string> done;
    std::string line;
    for (std::ifstream f(o.out); std::getline(f, line);) {
        const json j = json::parse(line, nullptr, false);
        if (!j.is_discarded()) {
            done.insert(jsonl_id(j));
        }
    }
    std::vector<request> res;
    for (std::ifstream f(o.in); std::getline(f, line);) {
        const json j = json::parse(line, nullptr, false);
        if (j.is_discarded() || done.count(jsonl_id(j))) {
            continue;
        }
        request r{ jsonl_id(j), common_tokenize(ctx, j.value("prompt", ""), true, true), j.value("prefill", "") };
        if (r.prompt.empty()) {
            LOG_WRN("%s: empty prompt, skipped\n", r.id.c_str());
            continue;
        }
        res.push_back(std::move(r));
    }
    return res;
}

// Intent: own all sequences and advance every request until all are done.
// Constraints: lane l uses the sequences l*(1+branches) ... ; the state changes only through step().
// Boundary conditions: run() returns false when decoding fails.
class fork_join_engine {
public:
    fork_join_engine(const fj_options & o, common_params & params, llama_model * model, llama_context * ctx) :
        o(o), params(params), model(model), ctx(ctx), mem(llama_get_memory(ctx)), vocab(llama_model_get_vocab(model)), batch(ctx), lanes(o.lanes) {
        branch_end_toks  = common_tokenize(ctx, o.format.branch_end, false, true);
        branch_tail_toks = common_tokenize(ctx, o.format.branch_tail, false, true);
        join_toks       = common_tokenize(ctx, o.format.join_begin, false, true);
        open_toks       = common_tokenize(ctx, o.format.fork_open, false, true);
        refeed     = o.refeed || llama_model_is_recurrent(model) || llama_model_is_hybrid(model);
        for (int l = 0; l < o.lanes; ++l) {
            lanes[l].branches.resize(o.branches);
        }
    }

    bool run() {
        requests = load_requests(o, ctx);
        out = jsonl_append(o.out);
        LOG_INF("requests: %zu, join: %s\n", requests.size(), refeed ? "decode again" : "shared KV cells");
        while (true) {
            for (int l = 0; l < o.lanes; ++l) {
                if (lanes[l].req < 0 && next < (int) requests.size()) {
                    start(l, next++);
                }
            }
            if (!step()) {
                return !failed;
            }
        }
    }

private:
    struct join { llama_seq_id src, dst; int from; };

    // Intent: detect a tag that the newest token has completed. Constraints: works for tags of one or several tokens.
    // Boundary conditions: the token may carry extra characters after the tag; a tag completed earlier does not count.
    static bool completes(const std::string & text, const std::string & tag, size_t n_new) {
        const size_t reach = tag.size() + n_new;
        const size_t at = text.find(tag, text.size() > reach ? text.size() - reach : 0);
        return at != std::string::npos && at + tag.size() + n_new > text.size();
    }

    common_sampler_ptr sampler(const std::string & key, float penalty) {
        auto s = params.sampling;
        s.seed = (uint32_t) std::hash<std::string>{}(key) + params.sampling.seed;
        s.penalty_repeat = penalty;
        s.penalty_last_n = 256;
        return common_sampler_ptr(common_sampler_init(model, s));
    }

    llama_seq_id seq_of(int l, int b) const { return l * (1 + o.branches) + 1 + b; }

    llama_seq_id spare_of(int l) const { return o.lanes * (1 + o.branches) + l; }

    void drop_joins(llama_seq_id dst) {
        joins.erase(std::remove_if(joins.begin(), joins.end(), [&](const join & j) { return j.dst == dst; }), joins.end());
    }

    void start(int l, int r) {
        lane & L = lanes[l];
        std::vector<thread> slots = std::move(L.branches);
        L = lane{};
        L.branches = std::move(slots);
        L.req = r;
        L.t0 = ggml_time_us();
        L.step0 = n_step;
        L.main.seq  = l * (1 + o.branches);
        L.main.live = true;
        L.text      = requests[r].prefill;
        L.main.smpl = sampler(requests[r].id, 1.0f);
        L.main.feed.assign(requests[r].prompt.begin(), requests[r].prompt.end());
        L.main.closed = o.mode != FJ_PLAIN && string_ends_with(L.text, o.format.fork_end); // a prefilled plan forks at once
    }

    void finish(int l, const char * reason) {
        lane & L = lanes[l];
        for (int s = 0; s <= o.branches; ++s) {
            llama_memory_seq_rm(mem, l * (1 + o.branches) + s, -1, -1);
        }
        llama_memory_seq_rm(mem, spare_of(l), -1, -1);
        drop_joins(L.main.seq);
        for (auto & b : L.branches) {
            if (b.live) { // an unfinished branch is still part of the answer text and of the critical path
                L.texts[b.plan] = b.text;
                L.longest = std::max(L.longest, b.n_gen);
            }
            b = thread{};
        }
        if (L.forked()) {
            L.n_critical += L.longest;
            for (int i = 0; i < (int) L.texts.size(); ++i) {
                if (i != L.winner) {
                    L.text += L.texts[i];
                }
            }
            if (L.winner >= 0) {
                L.text += L.texts[L.winner];
            }
        }
        const double ms = (ggml_time_us() - L.t0) / 1000.0;
        out << json{ {"id", requests[L.req].id}, {"reason", reason}, {"ms", ms}, {"steps", n_step - L.step0}, {"tokens", L.n_gen},
                     {"critical", L.n_critical}, {"forks", L.n_forks}, {"cut", L.n_cut}, {"nudged", L.n_nudged}, {"text", L.text} }
                   .dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
        LOG_INF("[%d/%zu] %s: %s, %d tokens in %.1f s = %.1f t/s, critical path %d, forks %d\n", ++n_done, requests.size(),
                requests[L.req].id.c_str(), reason, L.n_gen, ms / 1000, L.n_gen / ms * 1000, L.n_critical, L.n_forks);
        L.req = -1;
        L.main = thread{};
    }

    // Intent: give the free slots to waiting plans.
    // Constraints: serial mode keeps one branch alive. Boundary conditions: nothing waiting is a no-op.
    void spawn(int l) {
        lane & L = lanes[l];
        const int max_live = o.mode == FJ_SERIAL ? 1 : o.branches;
        int n_live = 0;
        for (const auto & b : L.branches) {
            n_live += b.live;
        }
        for (int i = 0; i < o.branches && n_live < max_live && !L.waiting.empty(); ++i) {
            thread & b = L.branches[i];
            if (b.live) {
                continue;
            }
            const std::string id = L.waiting.front();
            b = thread{};
            b.plan   = L.n_plans - (int) L.waiting.size();
            L.waiting.pop_front();
            b.seq    = seq_of(l, i);
            b.live   = true;
            b.n_past = L.fork_pos;
            b.text   = fork_join_branch_prefix(o.format, id);
            b.smpl   = sampler(requests[L.req].id + "/" + std::to_string(L.n_forks) + "/" + id, o.penalty < 0 ? o.format.penalty : o.penalty);
            llama_memory_seq_cp(mem, L.main.seq, b.seq, 0, L.fork_pos);
            for (llama_token t : common_tokenize(ctx, b.text, false, true)) {
                b.feed.push_back(t);
            }
            n_live++;
        }
    }

    // Intent: the main thread has decoded the fork tag, start its branches.
    // Constraints: L.main.n_past is the common start. Boundary conditions: without valid plans the main thread just goes on.
    void fork(int l) {
        lane & L = lanes[l];
        const auto ids = fork_join_plan_ids(L.text, o.format);
        if (ids.empty()) {
            return;
        }
        L.waiting.assign(ids.begin(), ids.end());
        L.n_plans    = (int) ids.size();
        L.fork_pos   = L.main.n_past;
        L.join_pos   = L.main.n_past;
        L.n_finished = 0;
        L.longest    = 0;
        L.longest_own = 0;
        L.done.assign(ids.size(), {});
        L.texts.assign(ids.size(), "");
        L.n_forks++;
        L.n_since = 0;
        spawn(l);
    }

    // Intent: hand the finished branch over to the main thread, and join after the last one.
    // Constraints: shared cells keep their positions. Boundary conditions: a cut branch is joined like a finished one;
    // if a branch has ended the whole answer and the format allows it, the request ends here.
    void finish_branch(int l, thread & b) {
        lane & L = lanes[l];
        L.join_pos = std::max(L.join_pos, b.n_past);
        L.longest  = std::max(L.longest, b.n_gen);
        L.texts[b.plan] = b.text;
        L.n_finished++;
        if (refeed) {
            L.done[b.plan] = b.toks;
        } else {
            joins.push_back({ b.seq, L.main.seq, L.fork_pos });
        }
        // the cells must stay invisible for siblings that start later, so the copy waits until all are done
        b.live = false;
        if (L.n_finished < L.n_plans) {
            if (refeed) {
                llama_memory_seq_rm(mem, b.seq, -1, -1);
            } else if (!L.waiting.empty()) {
                park(l, b);
            }
            spawn(l);
            return;
        }
        for (const auto & j : joins) {
            if (j.dst == L.main.seq) {
                llama_memory_seq_cp(mem, j.src, j.dst, j.from, -1);
                llama_memory_seq_rm(mem, j.src, -1, -1);
            }
        }
        drop_joins(L.main.seq);
        for (const auto & toks : L.done) {
            L.main.feed.insert(L.main.feed.end(), toks.begin(), toks.end());
        }
        L.main.n_past = refeed ? L.fork_pos : L.join_pos;
        L.main.feed.insert(L.main.feed.end(), join_toks.begin(), join_toks.end());
        for (const auto & t : L.texts) {
            L.text += t;
        }
        L.text += o.format.join_begin;
        L.n_critical += L.longest;
        L.longest = 0;
        L.n_plans = 0;
        if (L.answered && o.format.eog_ends) {
            finish(l, "stop");
        }
    }

    // Intent: keep the cells of a finished branch while its slot is reused by a later wave.
    // Constraints: one parking sequence per lane, placed after all lane sequences. Boundary conditions: parked cells keep their positions.
    void park(int l, thread & b) {
        const llama_seq_id spare = spare_of(l);
        llama_memory_seq_cp(mem, b.seq, spare, lanes[l].fork_pos, -1);
        llama_memory_seq_rm(mem, b.seq, -1, -1);
        joins.back().src = spare;
        for (size_t i = 0; i + 1 < joins.size(); ++i) {
            if (joins[i].src == spare) {
                joins.pop_back();
                break;
            }
        }
    }

    // Intent: queue the input of one thread. Constraints: only the last token needs logits. Boundary conditions: long input is split by n_batch.
    void push(thread & t) {
        while (!t.feed.empty() && batch.size() < (int) llama_n_batch(ctx)) {
            const llama_token id = t.feed.front();
            t.feed.pop_front();
            t.toks.push_back(id);
            t.i_batch = batch.size();
            batch.add(id, t.n_past++, t.seq, t.feed.empty());
        }
        if (!t.feed.empty()) {
            t.i_batch = -1;
        }
    }

    llama_token sample(lane & L, thread & t) {
        const llama_token id = common_sampler_sample(t.smpl.get(), ctx, t.i_batch);
        common_sampler_accept(t.smpl.get(), id, true);
        t.i_batch = -1;
        t.n_gen++;
        t.text += common_token_to_piece(ctx, id, true);
        t.feed.push_back(id);
        L.n_gen++;
        return id;
    }

    // Intent: free cells when the context is full, so that one long request does not end the others.
    // Constraints: ends the request with the most generated tokens and keeps its partial text; the batch keeps the tokens of the others.
    // Boundary conditions: the last request can be dropped too, then the batch is empty.
    void drop_largest() {
        int victim = -1;
        for (int l = 0; l < o.lanes; ++l) {
            if (lanes[l].req >= 0 && (victim < 0 || lanes[l].n_gen > lanes[victim].n_gen)) {
                victim = l;
            }
        }
        const auto tokens = batch.tokens;
        batch.clear();
        finish(victim, "context");
        for (const auto & t : tokens) {
            const int l = t.seq_id / (1 + o.branches);
            const int b = t.seq_id % (1 + o.branches);
            if (l == victim) {
                continue;
            }
            const int32_t i = batch.add(t.id, t.pos[0], t.seq_id, t.output);
            if (t.output) {
                (b == 0 ? lanes[l].main : lanes[l].branches[b - 1]).i_batch = i;
            }
        }
    }

    // Intent: decode one batch and advance every thread that got logits.
    // Constraints: at most n_batch tokens. Boundary conditions: nothing to decode or a decode error returns false; a full context drops one request.
    bool step() {
        batch.clear();
        for (auto & L : lanes) {
            if (L.req < 0) {
                continue;
            }
            if (!L.forked()) {
                push(L.main);
                continue;
            }
            for (auto & b : L.branches) {
                if (b.live) {
                    push(b);
                }
            }
        }
        if (batch.size() == 0) {
            return false;
        }
        int rc;
        while ((rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) == 1) { // no free cells, nothing was decoded
            drop_largest();
            if (batch.size() == 0) {
                return true;
            }
        }
        if (rc != 0) {
            LOG_ERR("decode failed: %d\n", rc);
            failed = true;
            return false;
        }
        n_step++;
        for (int l = 0; l < o.lanes; ++l) {
            if (lanes[l].req >= 0) {
                lanes[l].forked() ? advance_branches(l) : advance_main(l);
            }
        }
        return true;
    }

    void advance_main(int l) {
        lane & L = lanes[l];
        if (L.main.i_batch < 0) {
            return;
        }
        if (L.main.closed) { // the fork tag has been decoded
            L.main.closed = false;
            fork(l);
            if (L.forked()) {
                return;
            }
        }
        L.main.text.clear();
        const llama_token id = sample(L, L.main);
        L.n_critical++;
        L.n_since++;
        L.text += L.main.text;
        if (o.mode != FJ_PLAIN && fork_join_may_open(L.text, o.format, L.n_since, o.nudge)) {
            L.main.feed.insert(L.main.feed.end(), open_toks.begin(), open_toks.end());
            L.text += o.format.fork_open;
            L.n_since = 0; // a plan that gives no branches is not asked for again at once
            L.n_nudged++;
        }
        L.main.closed = o.mode != FJ_PLAIN && completes(L.text, o.format.fork_end, L.main.text.size());
        if (llama_vocab_is_eog(vocab, id)) {
            finish(l, "stop");
        } else if (L.n_gen >= o.limit) {
            finish(l, "limit");
        }
    }

    void advance_branches(int l) {
        lane & L = lanes[l];
        for (auto & b : L.branches) {
            if (!b.live || b.i_batch < 0) {
                continue;
            }
            if (b.closed) {
                b.i_batch = -1;
                finish_branch(l, b);
                if (!L.forked()) {
                    return;
                }
                continue;
            }
            const size_t n_before = b.text.size();
            const llama_token id = sample(L, b);
            if (completes(b.text, o.format.branch_end, b.text.size() - n_before)) {
                b.closed = true;
                L.longest_own = std::max(L.longest_own, b.n_gen);
                if (string_ends_with(b.text, o.format.branch_end)) { // otherwise the last token already carries a tail
                    b.feed.insert(b.feed.end(), branch_tail_toks.begin(), branch_tail_toks.end());
                }
            } else if (llama_vocab_is_eog(vocab, id) || (o.cut > 0 && L.n_finished * 2 >= L.n_plans && b.n_gen > o.cut * L.longest_own && !fork_join_inside_tag(b.text, o.format.branch_end))) {
                L.n_cut++;
                b.closed = true;
                if (llama_vocab_is_eog(vocab, id)) {
                    L.answered = true;
                    b.feed.pop_back();
                    if (o.race && o.format.eog_ends) { // the siblings solve the same problem or cannot change the answer any more
                        L.winner = b.plan;
                        finish(l, "stop");
                        return;
                    }
                }
                b.feed.insert(b.feed.end(), branch_end_toks.begin(), branch_end_toks.end());
                b.feed.insert(b.feed.end(), branch_tail_toks.begin(), branch_tail_toks.end());
                b.text += o.format.branch_end;
            }
        }
        if (L.n_gen >= o.limit) {
            finish(l, "limit");
        }
    }

    const fj_options & o;
    common_params    & params;
    llama_model      * model;
    llama_context    * ctx;
    llama_memory_t     mem;
    const llama_vocab * vocab;
    common_batch       batch;
    std::vector<lane>  lanes;
    std::vector<join>  joins;
    std::vector<request> requests;
    std::ofstream out;
    llama_tokens branch_end_toks;
    llama_tokens branch_tail_toks;
    llama_tokens join_toks;
    llama_tokens open_toks;
    bool     refeed = false;
    bool     failed = false;
    int      next   = 0;
    int      n_done = 0;
    uint64_t n_step = 0;
};

// Intent: parse options, load the model, run. Constraints: forces a unified KV cache. Boundary conditions: errors return 1.
int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    fj_options    opts;
    std::vector<char *> rest;
    common_init();
    if (!parse_options(argc, argv, opts, rest)) {
        LOG_ERR("usage: %s -m model.gguf --fj-in in.jsonl --fj-out out.jsonl [--fj-mode parallel|serial|plain] [--fj-lanes N] "
                "[--fj-branches N] [--fj-limit N] [--fj-cut X] [--fj-penalty X] [--fj-nudge N] [--fj-race] [--fj-refeed] [--fj-format npr|threads|threads-kv]\n", argv[0]);
        return 1;
    }
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_PARALLEL)) {
        return 1;
    }
    if (!std::ifstream(opts.in)) {
        LOG_ERR("cannot read %s\n", opts.in.c_str());
        return 1;
    }
    params.kv_unified = true;
    params.n_parallel = opts.lanes * (2 + opts.branches); // main, branches and one parking sequence per lane
    llama_backend_init();
    auto init = common_init_from_params(params);
    if (!init || !init->context()) {
        return 1;
    }
    const bool ok = fork_join_engine(opts, params, init->model(), init->context()).run();
    llama_backend_free();
    return ok ? 0 : 1;
}
