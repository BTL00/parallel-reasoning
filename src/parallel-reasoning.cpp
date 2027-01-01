// Intent: spend the spare batch capacity of a single user on parallel reasoning chains and on answer probes.
//   Every chain is regularly forked into a short probe that closes the thinking block and asks for the answer.
//   Probes advance one token per step inside the same batch as the chains, so they do not add decoding steps.
// Constraints: a probe never changes its chain; every sequence id has one owner; needs --kv-unified (forks copy no data).
//   Input is JSONL {id, prompt}, where prompt is fully rendered and ends inside the thinking block.
// Boundary conditions: a chain at its token limit is closed by a final probe; finished ids in the output file are skipped;
//   a full KV cache aborts with an error instead of dropping tokens.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "sampling.h"
#include "jsonl.h"
#include "quorum.h"

#include <nlohmann/json.hpp>

#include <clocale>
#include <cmath>
#include <deque>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

struct pr_options {
    std::string in, out;
    std::string think_end = "</think>";
    std::string probe     = "\n</think>\n\n**Final Answer:** \\boxed{"; // a "{" at the end is left for the model to write, see main()
    std::string opened    = "{";   // the brace that the probe text has opened, empty if the model writes it
    bool        race      = false; // race: one problem at a time, stop at the quorum; bank: run every chain to its end
    int         chains    = 8;
    int         probes    = 8;     // sequences reserved for probes
    int         every     = 256;   // tokens between two probes of one chain, 0 = only at the end
    int         limit     = 8192;  // thinking tokens per chain
    int         probe_max = 48;
    quorum_params quorum;
};

struct problem {
    std::string  id;
    llama_tokens prompt;
};

struct chain {
    int  prob    = -1; // index of the problem, -1 = free
    int  index   = 0;  // chain number within the problem
    int  n_past  = 0;
    int  n_gen   = 0;
    int  i_batch = -1;
    int  next_probe = 0;
    bool closing = false; // thinking ended, only the final probe is still running
    llama_token  sampled = LLAMA_TOKEN_NULL;
    llama_tokens tail;
    std::string  text;
    common_sampler * smpl = nullptr;
};

struct probe {
    int  owner   = -1; // chain slot, -1 = free
    int  n_past  = 0;
    int  n_at    = 0;
    int  i_batch = -1;
    int  n_out   = 0;
    bool final   = false;
    double logp  = 0.0;
    std::deque<llama_token> feed;
    std::string text;
};

// Intent: take the --pr-* options out of argv and leave the rest to the common parser.
// Constraints: every --pr option except --pr-race takes one value.
// Boundary conditions: an unknown option or a missing value returns false.
static bool parse_options(int argc, char ** argv, pr_options & o, std::vector<char *> & rest) {
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.rfind("--pr-", 0) != 0) {
            rest.push_back(argv[i]);
            continue;
        }
        if (a == "--pr-race") {
            o.race = true;
            continue;
        }
        if (i + 1 >= argc) {
            return false;
        }
        const std::string v = argv[++i];
        if      (a == "--pr-in")        { o.in = v; }
        else if (a == "--pr-out")       { o.out = v; }
        else if (a == "--pr-think-end") { o.think_end = v; string_process_escapes(o.think_end); }
        else if (a == "--pr-probe")     { o.probe = v; string_process_escapes(o.probe); }
        else if (a == "--pr-chains")    { o.chains = std::stoi(v); }
        else if (a == "--pr-probes")    { o.probes = std::stoi(v); }
        else if (a == "--pr-every")     { o.every = std::stoi(v); }
        else if (a == "--pr-limit")     { o.limit = std::stoi(v); }
        else if (a == "--pr-agree")     { o.quorum.n_agree = std::stoi(v); }
        else if (a == "--pr-stable")    { o.quorum.n_stable = std::stoi(v); }
        else if (a == "--pr-pmin")      { o.quorum.p_min = std::stof(v); }
        else                            { return false; }
    }
    return !o.in.empty() && !o.out.empty() && o.chains > 0 && o.probes > 0 && o.limit > 0;
}

// Intent: tell where the brace that starts the answer closes.
// Constraints: text is the brace opened by the probe text, if any, and the generated characters; text[0] is the brace. Boundary conditions: returns npos while still open or if text does not start with a brace.
static size_t closing_brace(const std::string & text) {
    int depth = 0;
    for (size_t i = 0; i < text.size() && text[0] == '{'; ++i) {
        depth += text[i] == '{' ? 1 : text[i] == '}' ? -1 : 0;
        if (depth == 0) {
            return i;
        }
    }
    return std::string::npos;
}

// Intent: mark the tokens that start with a closing brace.
// Constraints: reads the vocabulary once. Boundary conditions: a vocabulary without such tokens gives only zeros.
static std::vector<char> tokens_with_brace(llama_context * ctx, int n_vocab) {
    std::vector<char> res(n_vocab, 0);
    for (int i = 0; i < n_vocab; ++i) {
        const std::string piece = common_token_to_piece(ctx, i, false);
        res[i] = !piece.empty() && piece[0] == '}';
    }
    return res;
}

// Intent: load the problems that are not yet complete in the output file.
// Constraints: tokenizes with special tokens. Boundary conditions: unreadable input gives an empty list.
static std::vector<problem> load_problems(const pr_options & o, llama_context * ctx) {
    std::set<std::string> done;
    std::string line;
    std::ifstream prev(o.out);
    while (std::getline(prev, line)) {
        const json j = json::parse(line, nullptr, false);
        if (!j.is_discarded() && j.value("type", "") == "done") {
            done.insert(jsonl_id(j));
        }
    }
    std::vector<problem> res;
    std::ifstream in(o.in);
    while (std::getline(in, line)) {
        const json j = json::parse(line, nullptr, false);
        if (j.is_discarded() || done.count(jsonl_id(j))) {
            continue;
        }
        problem p{ jsonl_id(j), common_tokenize(ctx, j.value("prompt", ""), true, true) };
        if (p.prompt.empty()) {
            LOG_WRN("%s: empty prompt, skipped\n", p.id.c_str());
            continue;
        }
        res.push_back(std::move(p));
    }
    return res;
}

// Intent: run all problems and write probe, end and done events as JSONL.
// Constraints: single-threaded; owns all sequences of ctx.
// Boundary conditions: returns 1 when decoding fails, partial events stay in the file and the problem is run again later.
static int run(const pr_options & o, common_params & params, llama_model * model, llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const std::vector<char> braces = tokens_with_brace(ctx, n_vocab), no_braces;

    const llama_tokens probe_toks = common_tokenize(ctx, o.probe, false, true);
    const llama_tokens end_toks   = common_tokenize(ctx, o.think_end, false, true);
    std::vector<problem> problems = load_problems(o, ctx);
    LOG_INF("problems: %zu, probe tokens: %zu, think end tokens: %zu\n", problems.size(), probe_toks.size(), end_toks.size());

    std::ofstream out = jsonl_append(o.out);
    const int n_slots = params.n_parallel - o.probes;
    const int n_room  = (int) llama_n_batch(ctx) - params.n_parallel; // every running sequence also adds one token
    if (n_room < 1) {
        LOG_ERR("the batch size must be larger than -np\n");
        return 1;
    }
    std::vector<chain> slots(n_slots);
    std::vector<probe> probes(o.probes);
    std::vector<int>   left(problems.size(), o.chains);
    std::vector<quorum_tally> tally(problems.size(), quorum_tally(o.chains, o.quorum));
    std::vector<int64_t>  t0(problems.size(), 0);
    std::vector<uint64_t> s0(problems.size(), 0);
    std::vector<int64_t>  n_tok(problems.size(), 0);

    std::deque<std::pair<int, int>> jobs;
    for (int p = 0; p < (int) problems.size(); ++p) {
        for (int c = 0; c < o.chains; ++c) {
            jobs.push_back({ p, c });
        }
    }

    common_batch batch(ctx);
    uint64_t step = 0;
    int64_t  n_all = 0, n_probe_tok = 0;
    int      n_done = 0;
    const int64_t t_start = ggml_time_us();

    auto free_chain = [&](chain & c, int seq) {
        llama_memory_seq_rm(mem, seq, -1, -1);
        common_sampler_free(c.smpl);
        c = chain{};
    };
    auto free_probe = [&](probe & p, int seq) {
        llama_memory_seq_rm(mem, seq, -1, -1);
        p = probe{};
    };
    auto finish_problem = [&](int prob, const quorum_verdict & v, const char * reason) {
        out << json{ {"type", "done"}, {"id", problems[prob].id}, {"answer", v.answer}, {"votes", v.votes}, {"reason", reason},
                     {"ms", (ggml_time_us() - t0[prob]) / 1000}, {"steps", step - s0[prob]}, {"tokens", n_tok[prob]} }.dump() << std::endl;
        n_done++;
        const double sec = (ggml_time_us() - t_start) / 1e6;
        LOG_INF("[%d/%zu] %s -> %s (%d votes, %s) | %.0f s | chains %.1f t/s, probes %.1f t/s\n", n_done, problems.size(),
                problems[prob].id.c_str(), v.answer.c_str(), v.votes, reason, sec, n_all / sec, n_probe_tok / sec);
    };

    while (true) {
        // start new chains; in race mode only one problem is active
        bool busy = false;
        int  active = -1;
        for (const auto & c : slots) {
            if (c.prob >= 0) { busy = true; active = c.prob; }
        }
        batch.clear();
        for (int s = 0; s < n_slots && !jobs.empty(); ++s) {
            const auto [prob, idx] = jobs.front();
            if (slots[s].prob >= 0) {
                continue;
            }
            if (o.race && active >= 0 && prob != active) {
                break;
            }
            const auto & prompt = problems[prob].prompt;
            if (batch.size() > 0 && batch.size() + (int) prompt.size() > n_room) {
                break;
            }
            jobs.pop_front();
            if (t0[prob] == 0) { t0[prob] = ggml_time_us(); s0[prob] = step; }
            active = prob;
            chain & c = slots[s];
            c.prob  = prob;
            c.index = idx;
            auto sparams = params.sampling;
            sparams.seed = std::hash<std::string>{}(problems[prob].id) + 7919u * idx + params.sampling.seed;
            c.smpl = common_sampler_init(model, sparams);
            for (llama_token t : prompt) {
                if (batch.size() == n_room) { // a long prompt is decoded in parts, its end goes into the common batch
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                        LOG_ERR("decode failed, raise --ctx-size\n");
                        return 1;
                    }
                    batch.clear();
                }
                batch.add(t, c.n_past++, s, false);
            }
            batch.set_output(batch.size() - 1, true);
            c.i_batch = batch.size() - 1;
            c.next_probe = o.every > 0 ? o.every : o.limit + 1;
            busy = true;
        }
        if (!busy) {
            break;
        }

        // start probes that are due: the fork shares all cells of the chain
        for (int s = 0; s < n_slots; ++s) {
            chain & c = slots[s];
            const bool due = c.prob >= 0 && c.sampled != LLAMA_TOKEN_NULL && (c.closing ? c.next_probe >= 0 : c.n_gen >= c.next_probe);
            if (!due) {
                continue;
            }
            for (int k = 0; k < o.probes; ++k) {
                probe & p = probes[k];
                if (p.owner >= 0) {
                    continue;
                }
                p.owner  = s;
                p.final  = c.closing;
                p.n_at   = c.n_gen;
                p.text   = o.opened;
                p.n_past = c.n_past;
                llama_memory_seq_cp(mem, s, n_slots + k, -1, -1);
                if (!c.closing) {
                    p.feed.push_back(c.sampled);
                }
                p.feed.insert(p.feed.end(), probe_toks.begin(), probe_toks.end());
                c.next_probe = c.closing ? -1 : c.n_gen + o.every;
                break;
            }
        }

        // one token per running chain and per probe
        for (int s = 0; s < n_slots; ++s) {
            chain & c = slots[s];
            if (c.prob >= 0 && c.sampled != LLAMA_TOKEN_NULL && !c.closing) {
                c.i_batch = batch.size();
                batch.add(c.sampled, c.n_past++, s, true);
            }
        }
        for (int k = 0; k < o.probes; ++k) {
            probe & p = probes[k];
            if (p.owner >= 0) {
                const llama_token t = p.feed.front();
                p.feed.pop_front();
                p.i_batch = batch.size();
                batch.add(t, p.n_past++, n_slots + k, p.feed.empty());
                n_probe_tok++;
            }
        }
        if (batch.size() == 0) {
            continue; // a closing chain waits for a free probe
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("decode failed, raise --ctx-size or lower --pr-limit\n");
            return 1;
        }
        step++;

        for (int s = 0; s < n_slots; ++s) {
            chain & c = slots[s];
            if (c.prob < 0 || c.i_batch < 0) {
                continue;
            }
            const llama_token id = common_sampler_sample(c.smpl, ctx, c.i_batch);
            common_sampler_accept(c.smpl, id, true);
            c.i_batch = -1;
            c.sampled = id;
            c.n_gen++;
            n_all++;
            n_tok[c.prob]++;
            c.text += common_token_to_piece(ctx, id);
            c.tail.push_back(id);
            if (c.tail.size() > end_toks.size()) {
                c.tail.erase(c.tail.begin());
            }
            if (c.tail == end_toks || llama_vocab_is_eog(vocab, id) || c.n_gen >= o.limit) {
                c.closing    = true;
                c.next_probe = 0;
            }
        }

        for (int k = 0; k < o.probes; ++k) {
            probe & p = probes[k];
            if (p.owner < 0 || !p.feed.empty()) {
                continue;
            }
            const bool can_end = closing_brace(p.text + "}") != std::string::npos; // the next brace ends the answer
            const auto [id, p_id] = quorum_pick(llama_get_logits_ith(ctx, p.i_batch), n_vocab, can_end ? braces : no_braces);
            p.logp += std::log(p_id);
            p.n_out++;
            p.text += common_token_to_piece(ctx, id);
            const size_t end = closing_brace(p.text);
            const bool eog = llama_vocab_is_eog(vocab, id) || p.text.find('{') != 0; // no brace, no answer
            if (end == std::string::npos && !eog && p.n_out < o.probe_max) {
                p.feed.push_back(id);
                continue;
            }
            const std::string answer = end == std::string::npos ? "" : p.text.substr(1, end - 1);
            const float prob_answer = (float) std::exp(p.logp);
            chain & c = slots[p.owner];
            const int prob = c.prob;
            tally[prob].observe(c.index, answer, prob_answer, p.final);
            out << json{ {"type", p.final ? "end" : "probe"}, {"id", problems[prob].id}, {"chain", c.index}, {"n", p.n_at},
                         {"step", step - s0[prob]}, {"ms", (ggml_time_us() - t0[prob]) / 1000}, {"answer", answer}, {"p", prob_answer},
                         {"text", p.final ? c.text : std::string()} }.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
            const int  owner = p.owner;
            const bool final = p.final;
            free_probe(p, n_slots + k);
            if (final) {
                for (int j = 0; j < o.probes; ++j) { // an older probe must not outlive its chain
                    if (probes[j].owner == owner) { free_probe(probes[j], n_slots + j); }
                }
                free_chain(c, owner);
                left[prob]--;
            }
            const quorum_verdict v = tally[prob].verdict();
            if (left[prob] == 0) {
                finish_problem(prob, v, "all-ended");
            } else if (o.race && v.done) {
                for (int s = 0; s < n_slots; ++s) {
                    if (slots[s].prob == prob) { free_chain(slots[s], s); }
                }
                for (int j = 0; j < o.probes; ++j) {
                    if (probes[j].owner >= 0) { free_probe(probes[j], n_slots + j); }
                }
                while (!jobs.empty() && jobs.front().first == prob) {
                    jobs.pop_front();
                }
                finish_problem(prob, v, "quorum");
                break;
            }
        }
    }
    return 0;
}

// Intent: parse options, load the model and run.
// Constraints: forces a unified KV cache, because forks must share cells.
// Boundary conditions: bad options or a failed load return 1.
int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    pr_options    opts;
    std::vector<char *> rest;
    common_init();
    if (!parse_options(argc, argv, opts, rest)) {
        LOG_ERR("usage: %s -m model.gguf -np <chains+probes> --pr-in in.jsonl --pr-out out.jsonl [--pr-race] [--pr-chains N] [--pr-probes N] "
                "[--pr-every N] [--pr-limit N] [--pr-agree N] [--pr-stable N] [--pr-pmin P] [--pr-think-end S] [--pr-probe S]\n", argv[0]);
        return 1;
    }
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_PARALLEL)) {
        return 1;
    }
    if (params.n_parallel <= opts.probes) {
        LOG_ERR("-np must be larger than --pr-probes\n");
        return 1;
    }
    if (!std::ifstream(opts.in)) {
        LOG_ERR("cannot read %s\n", opts.in.c_str());
        return 1;
    }
    if (opts.probe.size() > 1 && opts.probe.back() == '{') {
        // "{D" is one token in many vocabularies, after a lone "{" the model is unsure of an answer that it knows
        opts.probe.pop_back();
        opts.opened.clear();
    }
    params.kv_unified = true;
    llama_backend_init();
    auto init = common_init_from_params(params);
    if (!init || !init->context()) {
        return 1;
    }
    const int rc = run(opts, params, init->model(), init->context());
    llama_backend_free();
    return rc;
}
