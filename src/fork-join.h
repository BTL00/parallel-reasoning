// Intent: describe a fork-join reasoning format, so that one engine can run models trained with different tags.
// Constraints: pure text logic without llama.cpp types, so it can be unit tested.
// Boundary conditions: a fork block without plans gives no branches; the caller then continues on the main thread.
#pragma once

#include <cctype>
#include <string>
#include <vector>

struct fork_join_format {
    std::string fork_begin   = "<guideline>";
    std::string fork_open    = "<guideline>\n";    // text that the engine writes to ask a model for a plan (--fj-nudge)
    std::string fork_end     = "</guideline>";      // when the main thread emits this, it forks
    std::vector<std::string> plan_begin = { "<plan>" }; // any of these starts a plan
    std::string branch_begin = "\n<step>\n{id}:";   // forced start of each branch
    std::string branch_end   = "</step>";           // when a branch emits this, it is finished
    std::string branch_tail  = "\n";                // forced text after branch_end, part of the branch
    std::string join_begin   = "<takeaway>\n";      // forced continuation of the main thread after the join
    bool        eog_ends     = false;               // a branch that ends the whole answer by itself also ends the request, after the join
    float       penalty      = 1.02f;               // repetition penalty inside the branches in the published evaluation of the model
    bool        refeed       = false;               // the model expects the finished branches as text after each other, not at shared positions
};

// Intent: the format of a model family by name: "npr" (Native Parallel Reasoner), "threads" (ThreadWeaver and Parason) or "threads-kv" (the same tags for models
// that were trained with branches at shared positions, such as our adapters, joined without decoding anything again).
// Constraints: "threads" was trained and evaluated with the branches fed again as plain text after each other, so it asks for the refeed join.
// Boundary conditions: an unknown name returns false and changes nothing.
inline bool fork_join_format_by_name(const std::string & name, fork_join_format & fmt) {
    if (name == "npr") {
        fmt = {};
        return true;
    }
    if (name == "threads" || name == "threads-kv") {
        fmt.fork_begin   = "<Outlines>";
        fmt.fork_open    = "<Parallel>\n<Outlines>\n";
        fmt.fork_end     = "</Outlines>";
        fmt.plan_begin   = { "<Outline>", "<Subtask>", "<Trial>" };
        fmt.branch_begin = "\n<Thread>\n{id}:";
        fmt.branch_end   = "</Thread>";
        fmt.branch_tail  = "";
        fmt.join_begin   = "\n";
        fmt.refeed       = name == "threads";
        fmt.eog_ends     = true;
        fmt.penalty      = 1.0f;
        return true;
    }
    return false;
}

// Intent: find the next plan tag from a position on. Constraints: the first one in the text wins, whatever its name. Boundary conditions: none left gives npos, n_tag is then 0.
inline size_t fork_join_next_plan(const std::string & text, const fork_join_format & fmt, size_t from, size_t & n_tag) {
    size_t best = std::string::npos;
    n_tag = 0;
    for (const auto & tag : fmt.plan_begin) {
        const size_t at = text.find(tag, from);
        if (at < best) {
            best  = at;
            n_tag = tag.size();
        }
    }
    return best;
}

// Intent: return the ids of the plans in the last fork block ("1", "2", "2.1").
// Constraints: only plans that carry a numeric id followed by ':' count; order is kept.
// Boundary conditions: no fork block, no valid plan, or a block that was closed before gives an empty list; duplicated ids are returned once.
inline std::vector<std::string> fork_join_plan_ids(const std::string & text, const fork_join_format & fmt) {
    std::vector<std::string> ids;
    const size_t begin = text.rfind(fmt.fork_begin);
    if (begin == std::string::npos) {
        return ids;
    }
    const size_t closed = text.find(fmt.fork_end, begin);
    if (closed != std::string::npos && text.find(fmt.fork_end, closed + 1) != std::string::npos) {
        return ids; // a stray end tag must not run the old plans again
    }
    size_t n_tag = 0;
    for (size_t at = fork_join_next_plan(text, fmt, begin, n_tag); at != std::string::npos; at = fork_join_next_plan(text, fmt, at, n_tag)) {
        at += n_tag;
        size_t i = at;
        while (i < text.size() && std::isspace((unsigned char) text[i])) {
            i++;
        }
        const size_t first = i;
        while (i < text.size() && (std::isdigit((unsigned char) text[i]) || (text[i] == '.' && i > first))) {
            i++;
        }
        const std::string id = text.substr(first, i - first);
        while (i < text.size() && std::isspace((unsigned char) text[i])) {
            i++;
        }
        if (id.empty() || i >= text.size() || text[i] != ':') {
            continue;
        }
        bool seen = false;
        for (const auto & prev : ids) {
            seen = seen || prev == id;
        }
        if (!seen) {
            ids.push_back(id);
        }
    }
    return ids;
}

// Intent: tell whether the engine may open a fork now: the main thread is thinking, has finished a paragraph and has not forked for n_nudge tokens.
// Constraints: the text of the main thread only; a fork that is already open is never touched. Boundary conditions: n_nudge <= 0 switches it off; a closed thinking block gives false.
inline bool fork_join_may_open(const std::string & text, const fork_join_format & fmt, int n_since, int n_nudge) {
    if (n_nudge <= 0 || n_since < n_nudge || text.size() < 2 || text.compare(text.size() - 2, 2, "\n\n") != 0 || text.find("</think>") != std::string::npos) {
        return false;
    }
    const size_t open = text.rfind(fmt.fork_begin);
    return open == std::string::npos || text.find(fmt.fork_end, open) != std::string::npos;
}

// Intent: tell whether the text ends inside a tag ("</st" for "</step>"). Constraints: the complete tag does not count. Boundary conditions: empty text gives false.
inline bool fork_join_inside_tag(const std::string & text, const std::string & tag) {
    for (size_t n = 1; n < tag.size() && n <= text.size(); ++n) {
        if (text.compare(text.size() - n, n, tag, 0, n) == 0) {
            return true;
        }
    }
    return false;
}

// Intent: build the forced start of a branch. Constraints: replaces the first {id}. Boundary conditions: no {id} returns the text unchanged.
inline std::string fork_join_branch_prefix(const fork_join_format & fmt, const std::string & id) {
    std::string s = fmt.branch_begin;
    const size_t at = s.find("{id}");
    return at == std::string::npos ? s : s.replace(at, 4, id);
}
