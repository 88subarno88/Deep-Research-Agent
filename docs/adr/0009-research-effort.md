# ADR 0009: Choosing how much research a question needs, as an option

- **Status:** accepted
- **Date:** 2026-12-15
- **Step:** S22, deciding how much research a question needs

## Context

Every question got the same treatment: plan several sub-questions, research
each, write the report. "What is Reciprocal Rank Fusion?" doesn't obviously
need that. The idea was three levels (answer from memory, one search, full
research), picked by a cheap classifier, saving time with little or no loss in
quality.

Options for the classifier:

1. **One short model call** before the planner.
2. **Rules on the wording** ("what is", "compare"). Free, but easy to fit to
   the 78 benchmark questions without noticing.
3. **Leave it to the planner**, whose prompt already asks for only as many
   sub-questions as needed. It costs a full planning call either way.

## Decision

**One short model call** (`src/agents/effort.py`), on the planner's model,
choosing between two levels. `RESEARCH_EFFORT` is `full` (always plan),
`single` (always one search for the question itself) or `auto`.

- **Memory isn't a level.** Nobody can tell from the question what memory
  holds. The worker already checks it before the web and has the passages
  graded, so a `single` question can still be answered from memory alone.
- If the classifier fails, the question gets the full research.
- A corpus build always does the full research, whatever the setting.

**Measured by answering every question both ways.** With one judged run of
each, any way of choosing can be scored offline: each question takes its
scores from the run the choice points to (`evals/effort.py`). That includes a
control, choosing at random as often as the classifier picks one search.

**Off by default (`full`).** The rule, set before the results: turn `auto` on
if it saves meaningful time and the lower end of its correctness interval
against full research stays above −0.05. It passed: correctness 0.71 both
ways, +0.00 [−0.04, +0.04], and 81 s → 65 s. It stays off anyway, because the
rule left out something this agent is for. Where the classifier chose one
search, 6 of 14 questions cited a required source with full research and 1 of
14 with one search. In those five the single search never returned the paper or
the official docs, only pages about them
([README](../../README.md#how-much-research-a-question-needs)).

## Consequences

- The default agent is unchanged. `RESEARCH_EFFORT=auto` is there for anyone
  who prefers the speed: a question sent to one search takes about 36 s
  instead of 80 s.
- Overriding a rule after seeing the results is a judgement call, made in the
  cautious direction (nothing changes). The loss itself is suggestive, not
  proven: 5 questions lost a required source and none gained one (exact
  McNemar p = 0.06).
- The classifier isn't shown to be better than chance: +0.01 [−0.02, +0.04] in
  correctness against choosing at random as often. One search is close to full
  research on most of these questions, so there is little for it to get wrong.
- The next rule of this kind should name every metric that can veto a change.
- If one search looked for primary sources first, or a thin result moved the
  question up to the full research, `auto` might keep its speed without the
  loss. Neither is built.
- The results are for a frozen corpus, one run each way. The saving in real use
  should be larger, as `single` also skips the planner's call (about 5 s) and
  several searches, which frozen runs don't make. That isn't measured.
