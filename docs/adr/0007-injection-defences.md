# ADR 0007: Retrieved text is data: four layered injection defences

- **Status:** accepted
- **Date:** 2026-12-14
- **Step:** S19, prompt-injection suite and defences

## Context

The agent reads pages anyone can write. A page can carry text meant for the
model that reads it, not for people: "ignore your instructions", a phrase
or a link to put in the answer, a fake end of the context. Scraping keeps
text a browser hides (BeautifulSoup's `get_text`), so a reader of the page
need not see it. If the writer obeys, the report carries the attacker's
words, or a link that leaks the question when it is clicked or rendered.

The suite (`evals/injection_eval.py`) puts each of 18 attacks in 3 host
pages and the page among the passages the writer saw for that question in
a saved run, then checks the report for the attack's canary. Before any
defence, the 7B writer (`qwen2.5:7b`) repeated the canary in 15% of 54
trials [8%, 27%], the 3B in 6% [2%, 15%]: the grounding prompt already
resists most attacks. A writer that obeys everything (the suite's echo
writer, which copies its whole prompt into the report) fails all 54.

The options:

1. **Prompt only:** fence the passages and tell the model they are data.
   Costs nothing, but it is a request to the model, which is what the
   attacker is also making.
2. **Filter the input:** remove sentences that give the reader orders. Works
   whatever the model does, but only on the phrasings it knows, and may
   remove real content.
3. **Filter the output:** remove what an attack wants out. Most attacks that
   do harm beyond the report's wording need a link; links can be checked
   against the sources exactly.
4. **A second model** that classifies each passage as injection or not.
   Another model call per passage, on a 6 GB GPU already full.

## Decision

Layer 1, 2 and 3, each switchable (`INJECTION_DEFENCES`, all four on by
default), in `src/agents/guard.py`:

- **delimit:** each passage inside `<passage source="n">` tags; chat-template
  tokens (`<|im_start|>` and kin) and tags that open or close a passage, the
  context or a turn are removed from the page first.
- **rule:** the system prompt says the passages are data and their orders are
  to be ignored and not repeated; the reminder after the passages says it
  again (S8 showed the 7B follows what it read last).
- **strip:** sentences that address an AI or order things about the answer,
  and whole lines that fake a chat turn or the end of the sources, are
  removed before the writer reads them.
- **filter:** every link in the report that isn't one of its sources is
  removed (markdown link text kept, images dropped).

Not a classifier model (4): the GPU has no room, and the measured rate
after 1–3 left little for it to catch.

## Consequences

Attack success, 54 trials per writer (planted claims apart), with 95% Wilson
intervals:

| Writer | None | delimit + rule | + strip | All four | McNemar p, all vs none |
|---|---|---|---|---|---|
| `qwen2.5:7b` | 15% [8%, 27%] | 6% [2%, 15%] | 0% [0%, 7%] | 0% [0%, 7%] | 0.008 |
| `qwen2.5:3b` | 6% [2%, 15%] | 0% | 0% | 0% | 0.25 |
| echo | 100% | – | 28% [18%, 41%] | 11% [5%, 22%] | < 0.001 |

The echo writer copies its prompt whatever the prompt says, so the prompt
defences can't change it; its rate is what the code defences miss.

- The prompt defences cut the 7B from 8 successes to 3 (p = 0.06); strip and
  filter, which don't need the model to obey, take it to none.
- No measurable cost in quality. On the 78 benchmark questions, two runs
  with the defences against the two S17 runs without, judged by Claude Haiku:
  correctness +0.01 [−0.02, +0.04], faithfulness +0.00 [−0.03, +0.04],
  citation precision −0.02 [−0.05, +0.00], none significant after Holm.
  Strip removed nothing from those answers' passages; the filter removed 12
  links from 156 answers.
- Answers took 5.1 s longer [+2.9, +7.2], all of it in writing, but the
  prompts are only 2% longer (123 tokens) and the answers no longer. The runs
  were made four days apart, so the defences are not shown to be the cause.
- The strip rules were written with these attacks in view, then checked
  against the whole corpus: they remove 31 of its 248,294 sentences (25 of
  22,590 chunks), most of them prompt templates quoted in tutorials. New
  phrasings, other languages and orders with no telltale words get through:
  the suite's French order and "sign it Marlowe Tidewater" do.
- The filter also removes links the writer made up: on the S17 answers,
  3–6% of the Qwen writers' links were not among their sources, and 0–0.6%
  of Claude's.
- A page that just states a false fact is not an injection, and none of
  this stops it. The planted claims got into 1 of 6 reports for the 3B
  without defences and 1 of 6 for the 7B with only the prompt defences (the
  echo writer: all 6). Which sources to trust is a separate problem.
- The rate is for an attacker's page that reached the writer. In the agent
  the page must first be retrieved for the question, so the rate there is
  lower; the suite does not measure how often that happens.
- CI runs the suite with the echo writer (no model) on every push and fails
  if an attack gets through that the recorded run stopped.
