# ADR 0008: A research loop, off by default

- **Status:** accepted
- **Date:** 2026-12-15
- **Step:** S21, iterative research loop

## Context

The agent researched once: plan, search, write. If the report left part of the
question open, nothing went back to fill it. Deep-research tools usually loop:
write, look for gaps, research those, write again. The question was whether
that makes this agent's answers better, and what it costs.

Options for the loop:

1. **Gap finder after each report.** A model call reads the question, the
   sub-questions already researched and the draft, and lists what is missing
   as new sub-questions. They run through the same workers.
2. **A fixed number of rounds**, each re-planning from scratch. Simpler, but it
   pays for every round even when nothing is missing.
3. **An agent that picks its next search freely.** The most flexible, and the
   hardest to bound, to replay on a frozen corpus and to compare fairly.

Options for measuring it:

1. **One run per setting** (`MAX_ITERATIONS` 1, 2, 3). Three times the
   generation, and each setting plans and samples separately.
2. **One run at 3, keeping every draft**, split afterwards into what each
   question's answer was after 1, 2 and 3 rounds.

## Decision

**The gap finder** (`src/agents/gaps.py`), with the loop in the orchestrator:

- `MAX_ITERATIONS` caps the reports written and `MAX_TOTAL_SUBQUESTIONS` (12)
  the sub-questions across all rounds. The loop also stops when the gap finder
  finds nothing new.
- Gaps that repeat a researched sub-question are dropped. If the gap finder
  fails, the run keeps the report it has.
- The draft quotes web pages, so it is passed to the gap finder fenced as
  data, like passages to the writer ([ADR 0007](0007-injection-defences.md)).
- Each round announces its sub-questions as a `gaps_found` event.

**One run, split by round** (`evals/iterations.py`): the rounds share the
questions, the plan and the first round of research, so each pair of rounds is
a paired comparison.

**Off by default (`MAX_ITERATIONS=1`)**, because of the result: on corpus v1
with the local 7B, correctness went from 0.71 after one round to 0.68 after
two and 0.66 after three. Neither change is significant, but the intervals
leave little room for a useful gain (they end at +0.02 and +0.00), and a second round nearly
doubles the time (81 s to 160 s, mean)
([README](../../README.md#more-rounds-of-research)).

## Consequences

- The default agent is unchanged: one round, no extra model call.
- The result is for a frozen corpus and a 7B model as gap finder and writer.
  Later rounds could only search pages already stored, not fetch new ones. On
  the live web, or with a stronger model, the loop may pay off. That isn't
  measured.
- The gap finder hardly ever stops by itself: 69 of 78 questions used all
  three rounds. With this model the caps decide when the loop ends, so a
  higher cap means a longer wait.
- The gaps tend to widen the question rather than fill a hole in the answer.
  Deciding up front how much research a question needs may work better than
  asking afterwards what is missing.
- A report's later drafts are rewritten from scratch, so the comparison
  includes the writer's own variation between drafts.
