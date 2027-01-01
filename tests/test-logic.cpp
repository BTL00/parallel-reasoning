// Intent: unit tests for the model-independent logic: plan parsing, branch prefixes, answer normalisation and voting.
// Constraints: no llama.cpp, no files, no randomness. Boundary conditions: the first failed check prints its line and exits with 1.
#include "fork-join.h"
#include "quorum.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

using ids = std::vector<std::string>;

// Intent: cover plan extraction. Constraints: default tags. Boundary conditions: no block, no id, duplicates, nested ids, an earlier block.
static void test_plans() {
    const fork_join_format f;
    CHECK(fork_join_plan_ids("", f).empty());
    CHECK(fork_join_plan_ids("<plan>1: a</plan>", f).empty());
    CHECK((fork_join_plan_ids("<guideline>\n<plan>1: a</plan>\n<plan> 2 : b</plan></guideline>", f) == ids{ "1", "2" }));
    CHECK((fork_join_plan_ids("<guideline><plan>1.1: a</plan><plan>1.2: b</plan>", f) == ids{ "1.1", "1.2" }));
    CHECK((fork_join_plan_ids("<guideline><plan>1: a</plan><plan>1: b</plan>", f) == ids{ "1" }));
    CHECK(fork_join_plan_ids("<guideline><plan>first: a</plan><plan>2 b</plan>", f).empty());
    CHECK((fork_join_plan_ids("<guideline><plan>1: a</plan></guideline> x <guideline><plan>7: b</plan>", f) == ids{ "7" }));
    CHECK((fork_join_plan_ids("<guideline><plan>1: a</plan></guideline>", f) == ids{ "1" }));
    CHECK(fork_join_plan_ids("<guideline><plan>1: a</plan></guideline> x </guideline>", f).empty());
    CHECK(fork_join_inside_tag("abc</st", "</step>") && fork_join_inside_tag("<", "</step>"));
    CHECK(!fork_join_inside_tag("abc</step>", "</step>") && !fork_join_inside_tag("", "</step>"));
    CHECK(fork_join_branch_prefix(f, "2") == "\n<step>\n2:");
    fork_join_format g;
    g.branch_begin = "<Thread>";
    CHECK(fork_join_branch_prefix(g, "2") == "<Thread>");
}

// Intent: cover the named formats. Constraints: text only. Boundary conditions: mixed plan tags keep their order, an unknown name changes nothing.
static void test_formats() {
    fork_join_format f;
    CHECK(!fork_join_format_by_name("other", f) && f.fork_end == "</guideline>");
    CHECK(fork_join_format_by_name("threads", f));
    CHECK((fork_join_plan_ids("<Parallel>\n<Outlines>\n<Trial>2: a</Trial>\n<Subtask> 1: b</Subtask>\n<Outline>3: c</Outline></Outlines>", f) == ids{ "2", "1", "3" }));
    CHECK(fork_join_plan_ids("<Outlines><plan>1: a</plan></Outlines>", f).empty());
    CHECK(fork_join_branch_prefix(f, "3") == "\n<Thread>\n3:");
    CHECK(f.refeed && f.eog_ends && f.penalty == 1.0f);
    CHECK(fork_join_format_by_name("threads-kv", f) && !f.refeed && f.eog_ends && fork_join_branch_prefix(f, "3") == "\n<Thread>\n3:");
    CHECK( fork_join_may_open("<think>\nA.\n\n", f, 200, 200) && !fork_join_may_open("<think>\nA.\n\n", f, 199, 200) && !fork_join_may_open("<think>\nA.\n\n", f, 200, 0));
    CHECK(!fork_join_may_open("<think>\nA.\n", f, 200, 200) && !fork_join_may_open("A</think>\n\n", f, 200, 200) && !fork_join_may_open("", f, 200, 200));
    CHECK(!fork_join_may_open("<Parallel>\n<Outlines>\n\n", f, 200, 200) && fork_join_may_open("<Outlines>1</Outlines>\n\n", f, 200, 200));
    CHECK(fork_join_format_by_name("npr", f) && f.fork_end == "</guideline>");
}

// Intent: cover answer normalisation. Constraints: formatting only, no maths. Boundary conditions: empty and punctuation-only answers.
static void test_normalize() {
    CHECK(quorum_normalize("").empty());
    CHECK(quorum_normalize(" $ ").empty());
    CHECK(quorum_normalize("1,024 .") == "1024");
    CHECK(quorum_normalize("\\dfrac{1}{2}") == quorum_normalize("\\frac{1}{2}"));
    CHECK(quorum_normalize("\\left(1, 2\\right)") == "(1,2)");
    CHECK(quorum_normalize("1,2") != quorum_normalize("12"));
    CHECK(quorum_normalize("1 1/2") != quorum_normalize("11/2"));
    CHECK(quorum_normalize("-12,345.5") == "-12345.5");
    CHECK(quorum_normalize("\\{1,100\\}") != quorum_normalize("\\{1100\\}"));
    CHECK(quorum_normalize("p - q") == quorum_normalize("p-q"));
    CHECK(quorum_normalize("12") != quorum_normalize("21"));
}

// Intent: cover the choice of the next probe token. Constraints: tokens 1 and 2 end the answer. Boundary conditions: no ending tokens, none allowed, a stronger digit, an empty vocabulary.
static void test_pick() {
    const std::vector<char> ends = { 0, 1, 1, 0 };
    const float split[] = { std::log(0.4f), std::log(0.35f), std::log(0.25f), -INFINITY };
    CHECK(quorum_pick(split, 4, {}).id == 0 && std::fabs(quorum_pick(split, 4, {}).p - 0.4) < 1e-6);
    CHECK(quorum_pick(split, 4, ends).id == 1 && std::fabs(quorum_pick(split, 4, ends).p - 0.6) < 1e-6);
    const float digit[] = { std::log(0.7f), std::log(0.2f), std::log(0.1f), -INFINITY };
    CHECK(quorum_pick(digit, 4, ends).id == 0 && std::fabs(quorum_pick(digit, 4, ends).p - 0.7) < 1e-6);
    CHECK(quorum_pick(split, 4, { 0, 0, 0, 0 }).id == 0);
    CHECK(quorum_pick(split, 0, ends).p == 0.0);
}

// Intent: cover the voting rules. Constraints: state changes only through observe(). Boundary conditions: one voter, unsure, unstable, empty, finished, out of range.
static void test_tally() {
    quorum_params p;
    p.n_agree = 2; p.n_stable = 2; p.p_min = 0.8f;
    {
        quorum_tally t(3, p);
        CHECK(!t.verdict().done && t.verdict().answer.empty());
        for (int i = 0; i < 5; ++i) { t.observe(0, "7", 0.99f, false); }
        CHECK(t.verdict().votes == 1 && !t.verdict().done);  // probing one chain often is still one vote
        t.observe(1, "7", 0.95f, false);
        CHECK(!t.verdict().done);                            // not stable yet
        t.observe(1, "7", 0.95f, false);
        CHECK(t.verdict().done && t.verdict().answer == "7" && t.verdict().chain == 0);
    }
    {
        quorum_tally t(3, p);
        for (int i = 0; i < 3; ++i) { t.observe(0, "7", 0.5f, false); t.observe(1, "7", 0.5f, false); }
        CHECK(!t.verdict().done);                            // agreement on a guess is not a quorum
        t.observe(0, "7", 0.1f, true);
        t.observe(1, "7", 0.1f, true);
        CHECK(t.verdict().done);                             // finished chains always vote
        t.observe(0, "8", 1.0f, false);
        CHECK(t.verdict().votes == 2);                       // a finished chain cannot change its mind
    }
    {
        quorum_tally t(2, p);
        t.observe(0, "", 1.0f, true);
        t.observe(1, "", 1.0f, true);
        CHECK(!t.verdict().done && t.verdict().votes == 0);
        t.observe(-1, "7", 1.0f, true);
        t.observe(9, "7", 1.0f, true);
        CHECK(t.verdict().votes == 0);
    }
    {
        quorum_tally t(2, p);
        t.observe(0, "7", 0.9f, false); t.observe(0, "8", 0.9f, false); t.observe(0, "7", 0.9f, false);
        CHECK(t.verdict().votes == 0);                       // a changed answer restarts the streak
    }
}

// Intent: run all tests. Constraints: none, pure logic. Boundary conditions: reaching the end means success.
int main() {
    test_plans();
    test_normalize();
    test_formats();
    test_pick();
    test_tally();
    std::printf("all logic tests passed\n");
    return 0;
}
