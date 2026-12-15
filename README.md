# policy-studio

A studio where a support lead writes an AI agent's policy in plain English, tests it on simulated customers, and sees exactly which line broke which conversation.

Runs on [tau2-bench](https://github.com/sierra-research/tau2-bench) (pinned as a submodule in `vendor/`).

Work in progress.

## Splits

`splits/split.json` divides each domain's frozen 50-task subset (airline, retail) into 25 dev and 25 held-out tasks, seed 20261214, made by `scripts/make_split.py` and committed before any run. Policy edits may only be motivated by dev failures. Headline numbers are on held-out.
