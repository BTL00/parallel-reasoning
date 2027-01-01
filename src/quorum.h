// Intent: decide when parallel reasoning chains agree well enough to stop thinking.
// Constraints: pure logic with no llama.cpp dependency, so it can be unit tested and replayed offline.
// Boundary conditions: empty answers never vote; one chain counts as one voter, however often it is probed.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <string>
#include <vector>

// Intent: tell whether the text is one number with thousands separators ("1,024", "-12,345,678.5").
// Constraints: groups after the first must have three digits. Boundary conditions: "1,2" and "(1,234)" are not such numbers.
inline bool quorum_is_grouped_number(const std::string & s) {
    size_t i = !s.empty() && s[0] == '-' ? 1 : 0;
    const auto digits = [&]() {
        const size_t first = i;
        while (i < s.size() && std::isdigit((unsigned char) s[i])) {
            i++;
        }
        return i - first;
    };
    const size_t head = digits();
    if (head < 1 || head > 3 || i >= s.size() || s[i] != ',') {
        return false;
    }
    while (i < s.size() && s[i] == ',') {
        i++;
        if (digits() != 3) {
            return false;
        }
    }
    if (i < s.size() && s[i] == '.') {
        i++;
        digits();
    }
    return i == s.size();
}

// Intent: make equivalent short answers compare equal ("1,024 " and "1024").
// Constraints: only removes formatting, it never evaluates math; different answers must stay different, so "1 1/2" keeps its space.
// Boundary conditions: an answer without content returns an empty string, which cannot vote.
inline std::string quorum_normalize(const std::string & s) {
    std::string out;
    bool space = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = s[i];
        if (std::isspace(c) || c == '$') {
            space = true;
            continue;
        }
        if (s.compare(i, 5, "\\left") == 0 && s.compare(i, 9, "\\leftarro") != 0)  { i += 4; continue; }
        if (s.compare(i, 6, "\\right") == 0 && s.compare(i, 10, "\\rightarro") != 0) { i += 5; continue; }
        if (space && !out.empty() && std::isdigit((unsigned char) out.back()) && std::isdigit(c)) {
            out += ' ';
        }
        space = false;
        if (s.compare(i, 6, "\\dfrac") == 0 || s.compare(i, 6, "\\tfrac") == 0) {
            out += "\\frac";
            i += 5;
            continue;
        }
        out += (char) c;
    }
    while (!out.empty() && out.back() == '.') {
        out.pop_back();
    }
    if (quorum_is_grouped_number(out)) {
        out.erase(std::remove(out.begin(), out.end(), ','), out.end());
    }
    return out;
}

struct quorum_choice {
    int    id = 0;
    double p  = 0.0;
};

// Intent: the greedy next token of a probe with its probability. Tokens that all end the answer ("}", "}.", "}$") count as one choice,
//   else a model that splits its certainty between them never looks sure.
// Constraints: ends[i] tells that token i ends the answer here; reads the logits only.
// Boundary conditions: an empty ends means that no token can end the answer; n < 1 returns token 0 with p = 0.
inline quorum_choice quorum_pick(const float * logits, int n, const std::vector<char> & ends) {
    int best = -1, best_end = -1;
    for (int i = 0; i < n; ++i) {
        int & b = !ends.empty() && ends[i] ? best_end : best;
        if (b < 0 || logits[i] > logits[b]) {
            b = i;
        }
    }
    if (best < 0 && best_end < 0) {
        return {};
    }
    const float top = std::max(best < 0 ? -INFINITY : logits[best], best_end < 0 ? -INFINITY : logits[best_end]);
    double sum = 0.0, sum_end = 0.0;
    for (int i = 0; i < n; ++i) {
        const double w = std::exp((double) logits[i] - top);
        sum += w;
        sum_end += !ends.empty() && ends[i] ? w : 0.0;
    }
    const double w_best = best < 0 ? 0.0 : std::exp((double) logits[best] - top);
    return best_end >= 0 && sum_end >= w_best ? quorum_choice{ best_end, sum_end / sum } : quorum_choice{ best, w_best / sum };
}

struct quorum_params {
    int   n_agree   = 2;    // chains that must currently hold the same answer
    int   n_stable  = 2;    // consecutive equal probes a running chain needs before it may vote
    float p_min     = 0.8f; // minimum probability of the newest probe; without it, early guesses agree with each other
};

struct quorum_verdict {
    bool        done   = false;
    std::string answer;
    int         chain  = -1; // the voter with the highest probability
    int         votes  = 0;
};

// Intent: hold the latest opinion of every chain and report the first quorum.
// Constraints: state changes only through observe(); a finished chain has a fixed vote.
// Boundary conditions: out-of-range chains are ignored; observations after finish() are ignored.
class quorum_tally {
public:
    quorum_tally(int n_chains, quorum_params params) : params(params), chains(std::max(0, n_chains)) {}

    // Intent: record one probe (final = false) or the answer at the natural end of thinking (final = true).
    // Constraints: only this chain's opinion changes.
    // Boundary conditions: an empty or changed answer restarts the streak; the probability of older probes is not kept.
    void observe(int chain, const std::string & raw, float p, bool final) {
        if (chain < 0 || chain >= (int) chains.size() || chains[chain].final) {
            return;
        }
        opinion & o = chains[chain];
        const std::string a = quorum_normalize(raw);
        o.streak = !a.empty() && a == o.answer ? o.streak + 1 : 1;
        o.answer = a;
        o.p      = p;
        o.final  = final;
    }

    // Intent: return the leading answer and whether it reached the quorum.
    // Constraints: read-only; ties are resolved by the summed probability.
    // Boundary conditions: no voters gives done = false and an empty answer.
    quorum_verdict verdict() const {
        struct group { int n = 0; float p = 0.0f; int best = -1; };
        std::map<std::string, group> groups;
        for (int i = 0; i < (int) chains.size(); ++i) {
            const opinion & o = chains[i];
            const bool may_vote = !o.answer.empty() && (o.final || (o.streak >= params.n_stable && o.p >= params.p_min));
            if (!may_vote) {
                continue;
            }
            group & g = groups[o.answer];
            g.n++;
            g.p += o.p;
            if (g.best < 0 || o.p > chains[g.best].p) {
                g.best = i;
            }
        }
        quorum_verdict v;
        float p_best = -1.0f;
        for (const auto & [answer, g] : groups) {
            if (g.n > v.votes || (g.n == v.votes && g.p > p_best)) {
                v.answer = answer;
                v.votes  = g.n;
                v.chain  = g.best;
                p_best   = g.p;
            }
        }
        v.done = v.votes >= std::max(1, params.n_agree);
        return v;
    }

private:
    struct opinion {
        std::string answer;
        float       p      = 0.0f;
        int         streak = 0;
        bool        final  = false;
    };

    quorum_params        params;
    std::vector<opinion> chains;
};
