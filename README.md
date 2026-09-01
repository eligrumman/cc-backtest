# cc-backtest — Claude Code token-spend backtester

Parses your **own local** Claude Code JSONL transcripts, re-prices every turn from real token
counts, then simulates what a set of config/behavior changes *would have* saved — and outputs an
interactive HTML report with a **comparable efficiency score (0–100)** plus a ranked list of
recommendations, each showing the marginal dollars it saves. You apply the changes manually; the
tool never touches your setup.

Because the score is spend-normalized, a \$300/mo user and a \$1,000/mo user can compare grades
directly.

## Run it

One-liner (nothing to install):

```
python3 <(curl -sSL https://raw.githubusercontent.com/eligrumman/cc-backtest/main/cc_backtest.py) --window 30d
```

Or clone/download and run locally:

```
python3 cc_backtest.py --window 30d
```

It writes `report.html` and opens it in your browser (`--no-open` to skip). Requires **Python 3.8+,
standard library only, zero dependencies.**

## Windows (`--window`)

| Value | Meaning |
|-------|---------|
| `30d` | Last 30 days (**default** — reflects your recent patterns) |
| `7d`  | Last 7 days (check whether changes you already made are helping) |
| `Nd`  | Last N days |
| `full` | Everything on disk |
| `YYYY-MM-DD` | From that date to now |

## Strategies

Each recommendation is one of two tiers:

- **PROVEN** — re-priced from your real token counts. High confidence.
- **ESTIMATED** — computed from a stated assumption about today's filesystem (skills, model mix).
  Directional, not a promise.

| id | tier | what it looks at |
|----|------|------------------|
| `keep_warm` | proven | Sessions that let the prompt cache expire between turns, paying full cache-write again instead of the 10×-cheaper cache-read. |
| `autocompact` | proven | Whether auto-compaction actually saved vs. cost tokens on your sessions. |
| `long_sessions` | proven | Runaway sessions whose context bloats past ~200k tokens, inflating every later turn's cache-read. Flags single-session concentration. |
| `redundant_reads` | proven | The same file Read/Grep'd repeatedly with no edit in between. |
| `model_routing` | estimated | Opus turns that a Sonnet-class model could have handled (subagents, short outputs). |
| `repeated_flows` | estimated | Near-identical first-prompts you send again and again — candidates to turn into a script instead of re-paying the LLM. |
| `preamble_trim` | estimated | The skill/tool catalog injected into **every** prompt. Progressive disclosure trims what's loaded. |

The headline **score uses only the PROVEN optimized cost**; estimated savings are shown as a
separate, dimmer bracket and never folded into the grade. Recommendations stack *marginally* — each
is re-priced after the previous one is applied, so the listed savings sum to the true total with no
double-counting.

## Privacy

**100% local. Nothing leaves your machine.** No network calls, no telemetry, no uploads. The tool
only *reads* `~/.claude/projects/**.jsonl` and `~/.claude/skills`, and *writes* one `report.html`
next to itself.

⚠️ The generated `report.html` **does** contain your project names, sample prompts, and dollar
amounts. Don't post it publicly without redacting first. (This repo's `.gitignore` excludes
`*.html` and `.cache/` so you can't commit it by accident.)
