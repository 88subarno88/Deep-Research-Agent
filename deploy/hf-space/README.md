---
title: Deep Research Agent
emoji: 🔎
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Multi-agent research that writes cited reports
---

# Deep Research Agent (demo)

Ask a research question: a planner splits it into sub-questions, workers search
the web and a pgvector memory in parallel, and a writer returns a report with
numbered citations. You see the plan and each sub-question as it finishes.

This demo runs Gemini 2.5 Flash with at most 3 sub-questions, and allows a few
questions per visitor and a daily total, to stay within free quotas. The code,
the benchmark and how it was measured:
https://github.com/88subarno88/Deep-Research-Agent
