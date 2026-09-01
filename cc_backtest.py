#!/usr/bin/env python3
"""
cc_backtest.py — Claude Code token-spend backtester (single-file bundle).

Parses your own local Claude Code JSONL transcripts, re-prices them under
current cache/model pricing, simulates config/strategy changes, and outputs
an interactive HTML report with a comparable efficiency score (0-100) plus
ranked, marginal $-saving recommendations you apply manually.

100% local: reads only ~/.claude/projects/*.jsonl and ~/.claude/skills, and
writes one HTML report file. No network calls, no telemetry.

Usage:
    python3 cc_backtest.py --window 7d
    python3 cc_backtest.py --window 30d --projects-dir ~/.claude/projects
    python3 cc_backtest.py --window full --out /tmp/report.html --no-open
    python3 cc_backtest.py --window 2026-08-01 --cache

Python 3 stdlib only. This file is a single-module bundle of (originally)
core.py, strategy_base.py, context.py, stack.py, strat_cache.py,
strat_behavior.py, strat_estimated.py, report.py, and backtest.py, plus the
JSONL-parsing helpers it needs from cache_scan.py. See tools/backtest/ in
the source repo for the unbundled, actively-developed modules.
"""

from __future__ import annotations

import argparse
import difflib
import html as _html
import json
import math
import re
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone, date
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional


# =============================================================================
# === cache_scan.py (parser helpers, inlined verbatim) =======================
# =============================================================================

# TTL of each cache bucket, used to flag a cold rebuild after an idle gap.
TTL_SECONDS = {
    "1h": 3600,
    "5m": 300,
}

# A cache-creation event below this many tokens is noise (small system
# prompt deltas, tool-def churn, etc.) and should not count as a
# "cache miss after gap" rebuild.
NOISE_FLOOR_TOKENS = 5000


def classify_transcript(path: Path) -> tuple[bool, str]:
    """Classify a transcript file by its PATH (not isSidechain — ccusage,
    token-optimizer, and Total Recall all ignore isSidechain since it is
    unreliable). True/"workflow_subagent" when the path contains a
    "subagents/workflows" segment, True/"subagent" when it contains a
    "subagents" segment or the filename stem starts with "agent-",
    otherwise False/"main"."""
    parts = path.parts
    if "subagents" in parts:
        if "workflows" in parts:
            return True, "workflow_subagent"
        return True, "subagent"
    if path.stem.startswith("agent-"):
        return True, "subagent"
    return False, "main"


def parse_timestamp(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        # Handle trailing "Z" (UTC) which datetime.fromisoformat doesn't
        # accept on Python < 3.11.
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def iter_jsonl_records(path: Path) -> Iterator[dict]:
    """Yield parsed JSON objects from a .jsonl file, skipping bad lines."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError as exc:
        print(f"warning: could not read {path}: {exc}", file=sys.stderr)


def extract_assistant_turns(path: Path) -> list[dict]:
    """Extract raw assistant-turn records (numeric/id fields only) from
    one session file, in timestamp order.

    Claude Code emits cumulative streaming usage chunks: the same
    assistant turn (identified by requestId, falling back to
    message.id) can appear on several JSONL lines, each carrying a
    running-total usage snapshot. Summing every line would double- (or
    N-)count tokens for that turn. Instead we group lines by
    requestId/message.id and take the MAX of each usage field across
    the group -- the max is the final cumulative total for that turn.
    This mirrors the dedup approach used by ccusage and
    token-optimizer. Records with neither requestId nor message.id are
    kept as their own row, undeduped (same fallback ccusage uses).
    """
    groups: dict[Any, dict] = {}
    ungrouped: list[dict] = []

    for rec in iter_jsonl_records(path):
        if rec.get("type") != "assistant":
            continue
        message = rec.get("message") or {}
        usage = message.get("usage") or {}
        if not usage:
            # No usage block -> not a billable API turn (e.g. a
            # synthetic/local record). Skip.
            continue

        cache_creation = usage.get("cache_creation") or {}
        ts_raw = rec.get("timestamp")
        ts_parsed = parse_timestamp(ts_raw)

        key = rec.get("requestId") or message.get("id")

        entry = {
            "session_id": rec.get("sessionId"),
            "uuid": rec.get("uuid"),
            "parent_uuid": rec.get("parentUuid"),
            "request_id": rec.get("requestId"),
            "timestamp": ts_raw,
            "_ts_parsed": ts_parsed,
            "model": message.get("model"),
            "input_tokens": usage.get("input_tokens", 0) or 0,
            "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0) or 0,
            "cache_creation_1h": cache_creation.get("ephemeral_1h_input_tokens", 0) or 0,
            "cache_creation_5m": cache_creation.get("ephemeral_5m_input_tokens", 0) or 0,
            "output_tokens": usage.get("output_tokens", 0) or 0,
        }

        if key is None:
            ungrouped.append(entry)
            continue

        existing = groups.get(key)
        if existing is None:
            groups[key] = entry
            continue

        # Later cumulative chunk for the same turn: keep the max of
        # each usage field, and prefer the latest timestamp/uuid seen
        # (they track the running snapshot).
        for fld in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "cache_creation_1h",
            "cache_creation_5m",
            "output_tokens",
        ):
            existing[fld] = max(existing[fld], entry[fld])
        if entry["_ts_parsed"] is not None and (
            existing["_ts_parsed"] is None or entry["_ts_parsed"] >= existing["_ts_parsed"]
        ):
            existing["timestamp"] = entry["timestamp"]
            existing["_ts_parsed"] = entry["_ts_parsed"]
            existing["uuid"] = entry["uuid"]
            existing["parent_uuid"] = entry["parent_uuid"]
            existing["model"] = entry["model"] or existing["model"]

    raw = list(groups.values()) + ungrouped

    # Sort by parsed timestamp (None sorts first via fallback ordinal),
    # preserving original file order as a tiebreak/fallback.
    raw.sort(key=lambda r: (r["_ts_parsed"] is None, r["_ts_parsed"] or datetime.min.replace(tzinfo=timezone.utc)))
    return raw


def derive_rows(path: Path, project_slug: str, raw_turns: list[dict]) -> list[dict]:
    is_subagent, transcript_kind = classify_transcript(path)
    rows = []
    prev_ts: Optional[datetime] = None
    for idx, t in enumerate(raw_turns):
        ts_parsed = t["_ts_parsed"]
        gap_seconds: Optional[float] = None
        if ts_parsed is not None and prev_ts is not None:
            gap_seconds = (ts_parsed - prev_ts).total_seconds()

        c1h = t["cache_creation_1h"]
        c5m = t["cache_creation_5m"]
        creation_total = t["cache_creation_input_tokens"]

        # Determine the active TTL bucket for this turn's cache write
        # (whichever bucket got tokens; if both/neither, fall back to
        # the shorter 5m TTL as the conservative default).
        if c1h > 0 and c5m == 0:
            active_ttl = TTL_SECONDS["1h"]
        elif c5m > 0 and c1h == 0:
            active_ttl = TTL_SECONDS["5m"]
        elif c1h > 0 and c5m > 0:
            active_ttl = max(TTL_SECONDS["1h"], TTL_SECONDS["5m"])
        else:
            active_ttl = TTL_SECONDS["5m"]

        cache_miss_after_gap = bool(
            gap_seconds is not None
            and gap_seconds > active_ttl
            and t["cache_read_input_tokens"] == 0
            and creation_total > NOISE_FLOOR_TOKENS
        )

        rows.append(
            {
                "project_slug": project_slug,
                "file_path": str(path),
                "session_id": t["session_id"],
                "turn_index": idx,
                "uuid": t["uuid"],
                "parent_uuid": t["parent_uuid"],
                "request_id": t["request_id"],
                "timestamp": t["timestamp"],
                "model": t["model"],
                "input_tokens": t["input_tokens"],
                "cache_read_input_tokens": t["cache_read_input_tokens"],
                "cache_creation_input_tokens": creation_total,
                "cache_creation_1h": c1h,
                "cache_creation_5m": c5m,
                "output_tokens": t["output_tokens"],
                "gap_seconds": gap_seconds,
                "active_ttl_seconds": active_ttl,
                "cache_miss_after_gap": cache_miss_after_gap,
                "is_subagent": is_subagent,
                "transcript_kind": transcript_kind,
            }
        )
        if ts_parsed is not None:
            prev_ts = ts_parsed
    return rows


def find_session_files(projects_dir: Path, since_days: Optional[int]) -> list[Path]:
    if not projects_dir.exists():
        return []

    cutoff: Optional[datetime] = None
    if since_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=since_days)

    # Recursive discovery, scoped strictly to projects_dir, to catch all
    # three transcript shapes:
    #   <slug>/<session>.jsonl                                  (main)
    #   <slug>/<session>/subagents/<agent>.jsonl                (subagent)
    #   <slug>/<session>/subagents/workflows/<wf>/<agent>.jsonl (workflow subagent)
    # This intentionally does NOT broaden to ~/.claude at large (that
    # would wrongly pull in history.jsonl, jobs/**/timeline.jsonl,
    # plugin logs, etc.).
    files: list[Path] = []
    for jsonl_path in projects_dir.rglob("*.jsonl"):
        if cutoff is not None:
            try:
                mtime = datetime.fromtimestamp(jsonl_path.stat().st_mtime, tz=timezone.utc)
            except OSError:
                continue
            if mtime < cutoff:
                continue
        files.append(jsonl_path)
    files.sort()
    return files


# =============================================================================
# === core.py (data model + load/price pipeline) =============================
# =============================================================================

# --- pricing constants (Family A, copied verbatim from session_cost.py) ----

READ_MULT = 0.1  # cache read           = 0.1x  base
WRITE_MULT_1H = 2.0  # cache create, 1h TTL = 2.0x  base
WRITE_MULT_5M = 1.25  # cache create, 5m TTL = 1.25x base
OUTPUT_MULT = 5.0  # output tokens        = 5x    base

# Date sonnet-5 intro pricing ($2.00/1M input) ended; $3.00/1M applies at/after.
SONNET5_PRICE_CHANGE_DATE = date(2026, 9, 1)
SONNET5_RATE_BEFORE = 2.0
SONNET5_RATE_AFTER = 3.0


def base_rate(model: Optional[str], when: Optional[datetime] = None) -> float:
    """Base $/1M input tokens by model substring.

    Matches session_cost.py's Family-A table for every model except
    sonnet-5, which is date-aware: $2.00/1M before 2026-09-01 (intro pricing),
    $3.00/1M on/after 2026-09-01. When `when` is None, falls back to the
    static Family-A value (2.0, i.e. pre-change) for backward compatibility
    with callers that don't have a timestamp.
    """
    m = (model or "").lower()
    if "opus" in m:
        return 5.0
    if "sonnet-5" in m:
        if when is None:
            return SONNET5_RATE_BEFORE
        d = when.astimezone(timezone.utc).date() if when.tzinfo else when.date()
        return SONNET5_RATE_BEFORE if d < SONNET5_PRICE_CHANGE_DATE else SONNET5_RATE_AFTER
    if "sonnet" in m:
        return 3.0
    if "haiku" in m:
        return 1.0
    if "fable" in m:
        return 10.0
    return 0.0  # non-Anthropic / external -> billed $0


def norm_model(model: Optional[str]) -> str:
    """Strip a trailing -YYYYMMDD date suffix so ids match report model names."""
    if not model:
        return model or "?"
    return re.sub(r"-\d{8}$", "", model)


def dedup_key(rec: dict, msg: dict):
    """ccusage-style dedup: (messageId, requestId) across resumed/compacted files."""
    mid = msg.get("id")
    rid = rec.get("requestId")
    if mid and rid:
        return (mid, rid)
    return None


# --- dataclasses -------------------------------------------------------------


@dataclass
class Turn:
    model: str
    ts: Optional[datetime]
    input_tokens: int
    output_tokens: int
    cache_read: int
    cache_create_1h: int
    cache_create_5m: int
    prefix_tokens: int  # context size at this turn = cache_read + cache_create
    gap_seconds: Optional[float]
    cache_miss_after_gap: bool
    transcript_kind: str
    is_compaction: bool = False
    effort: Optional[str] = None  # not present in current transcripts; reserved

    def split_cost(self) -> float:
        """Date-aware SPLIT $ for this turn, consistent with session_cost.py's
        compute_turn_costs SPLIT branch (honors the 1h/5m cache-creation split)."""
        r = base_rate(self.model, self.ts)
        if r == 0.0:
            return 0.0
        read_cost = self.cache_read * READ_MULT * r
        out_cost = self.output_tokens * OUTPUT_MULT * r
        inp_cost = self.input_tokens * r
        write_cost = (self.cache_create_1h * WRITE_MULT_1H + self.cache_create_5m * WRITE_MULT_5M) * r
        return (inp_cost + write_cost + read_cost + out_cost) / 1e6

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat() if self.ts is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Turn":
        d = dict(d)
        ts = d.get("ts")
        d["ts"] = parse_timestamp(ts) if ts else None
        return cls(**d)


@dataclass
class Session:
    session_id: str
    project: str
    path: str
    transcript_kind: str
    model_mix: dict  # dict[str,int] model -> turn count
    turns: list  # list[Turn]
    start_ts: Optional[datetime]
    end_ts: Optional[datetime]
    n_turns: int
    compaction_events: list  # list[dict]
    max_prefix: int
    total_split_cost: float
    cost_state_usd: Optional[float] = None

    @property
    def duration_hours(self) -> float:
        if self.start_ts is None or self.end_ts is None:
            return 0.0
        return max(0.0, (self.end_ts - self.start_ts).total_seconds() / 3600.0)

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "project": self.project,
            "path": self.path,
            "transcript_kind": self.transcript_kind,
            "model_mix": self.model_mix,
            "turns": [t.to_dict() for t in self.turns],
            "start_ts": self.start_ts.isoformat() if self.start_ts else None,
            "end_ts": self.end_ts.isoformat() if self.end_ts else None,
            "n_turns": self.n_turns,
            "compaction_events": self.compaction_events,
            "max_prefix": self.max_prefix,
            "total_split_cost": self.total_split_cost,
            "cost_state_usd": self.cost_state_usd,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Session":
        return cls(
            session_id=d["session_id"],
            project=d["project"],
            path=d["path"],
            transcript_kind=d["transcript_kind"],
            model_mix=d["model_mix"],
            turns=[Turn.from_dict(t) for t in d["turns"]],
            start_ts=parse_timestamp(d["start_ts"]) if d.get("start_ts") else None,
            end_ts=parse_timestamp(d["end_ts"]) if d.get("end_ts") else None,
            n_turns=d["n_turns"],
            compaction_events=d.get("compaction_events", []),
            max_prefix=d.get("max_prefix", 0),
            total_split_cost=d.get("total_split_cost", 0.0),
            cost_state_usd=d.get("cost_state_usd"),
        )


# --- compaction / cost-state extraction --------------------------------------


def _scan_compaction_and_cost_state(path: Path) -> tuple[list[dict], Optional[float]]:
    """Scan a transcript file for compactMetadata events (autocompact_poc.py's
    approach: a record's top-level `compactMetadata` dict containing
    "preTokens") and the last `type: cost-state` record's totalCostUSD (for
    cross-reconciliation only — not used in split-cost totals)."""
    events: list[dict] = []
    cost_state_usd: Optional[float] = None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cm = d.get("compactMetadata")
                if isinstance(cm, dict) and "preTokens" in cm:
                    events.append(
                        {
                            "trigger": cm.get("trigger"),
                            "preTokens": cm.get("preTokens", 0) or 0,
                            "postTokens": cm.get("postTokens", 0) or 0,
                            "cumulativeDroppedTokens": cm.get("cumulativeDroppedTokens", 0) or 0,
                            "ts": d.get("timestamp"),
                        }
                    )
                    continue
                if d.get("type") == "cost-state" and "totalCostUSD" in d:
                    cost_state_usd = d.get("totalCostUSD")
    except OSError:
        pass
    return events, cost_state_usd


# --- window parsing -----------------------------------------------------------


def _parse_window(window: str) -> Optional[datetime]:
    """Return the cutoff datetime (UTC, inclusive) for a window spec, or None
    for "full" (no filtering). Accepts "full", "Nd" (e.g. "30d", "7d"), or an
    ISO date "YYYY-MM-DD" (meaning since that date, inclusive)."""
    w = (window or "").strip().lower()
    if w == "full":
        return None
    m = re.fullmatch(r"(\d+)d", w)
    if m:
        days = int(m.group(1))
        return datetime.now(timezone.utc) - timedelta(days=days)
    # ISO date
    try:
        dt = datetime.fromisoformat(window)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        raise ValueError(f"Unrecognized --window value: {window!r} (expected 'full', 'Nd', or 'YYYY-MM-DD')")


# --- main entry point ---------------------------------------------------------


def load_sessions(projects_dir: Optional[Path] = None, window: str = "30d") -> list:
    """Load and parse all Claude Code session transcripts under `projects_dir`
    (default ~/.claude/projects), including nested subagent/workflow_subagent
    jsonls, filtered by `window` on each session's end_ts.

    A GLOBAL cross-file (messageId, requestId) dedup set is threaded across
    every file scanned so resumed/compacted sessions don't double-count shared
    turns. Returns a list[Session].
    """
    if projects_dir is None:
        projects_dir = Path.home() / ".claude" / "projects"
    projects_dir = Path(projects_dir).expanduser()

    cutoff = _parse_window(window)

    # find_session_files' since_days filters by file mtime, which is too
    # coarse (mtime is last-write, not session end); we don't pass since_days
    # here and instead filter by parsed end_ts below, matching the interface's
    # documented "Filter sessions by end_ts within window" behavior.
    files = find_session_files(projects_dir, since_days=None)

    seen_keys: set = set()  # GLOBAL cross-file dedup (messageId, requestId)
    sessions: list[Session] = []

    for path in files:
        try:
            project_slug = path.relative_to(projects_dir).parts[0]
        except ValueError:
            project_slug = path.parent.name

        raw_turns = extract_assistant_turns(path)
        if not raw_turns:
            continue

        is_subagent, transcript_kind = classify_transcript(path)
        rows = derive_rows(path, project_slug, raw_turns)

        # Global dedup on top of extract_assistant_turns' per-file requestId
        # grouping: some resumed/compacted sessions re-emit earlier turns
        # verbatim in a new file. We dedup by (message.id-equivalent via
        # request_id, request_id) using the same key scheme as
        # session_cost.py/autocompact_poc.py's dedup_key.
        turns: list[Turn] = []
        model_mix: dict = {}
        max_prefix = 0

        for row, raw in zip(rows, raw_turns):
            # Note: extract_assistant_turns already collapses streaming chunks
            # per requestId within a file; this global set additionally drops
            # exact-duplicate turns replayed verbatim across resumed files.
            dkey = row["request_id"] or raw.get("uuid")
            if dkey is not None:
                if dkey in seen_keys:
                    continue
                seen_keys.add(dkey)

            ts = parse_timestamp(row["timestamp"]) if row["timestamp"] else None
            prefix = row["input_tokens"] + row["cache_read_input_tokens"] + row["cache_creation_input_tokens"]
            max_prefix = max(max_prefix, prefix)

            model = row["model"]
            model_mix[model] = model_mix.get(model, 0) + 1

            turns.append(
                Turn(
                    model=model,
                    ts=ts,
                    input_tokens=row["input_tokens"],
                    output_tokens=row["output_tokens"],
                    cache_read=row["cache_read_input_tokens"],
                    cache_create_1h=row["cache_creation_1h"],
                    cache_create_5m=row["cache_creation_5m"],
                    prefix_tokens=prefix,
                    gap_seconds=row["gap_seconds"],
                    cache_miss_after_gap=row["cache_miss_after_gap"],
                    transcript_kind=transcript_kind,
                    is_compaction=False,
                )
            )

        if not turns:
            continue

        compaction_events, cost_state_usd = _scan_compaction_and_cost_state(path)

        start_ts = turns[0].ts
        end_ts = turns[-1].ts
        # end_ts fallback: some turns may have unparseable timestamps; use max
        # over all non-None turn timestamps.
        ts_values = [t.ts for t in turns if t.ts is not None]
        if ts_values:
            start_ts = min(ts_values)
            end_ts = max(ts_values)

        if cutoff is not None and end_ts is not None and end_ts < cutoff:
            continue
        if cutoff is not None and end_ts is None:
            # No parseable timestamps at all -> exclude from windowed results
            # (can't confirm it's in-window); include only under "full".
            continue

        total_split_cost = sum(t.split_cost() for t in turns)

        session_id = path.stem

        sessions.append(
            Session(
                session_id=session_id,
                project=project_slug,
                path=str(path),
                transcript_kind=transcript_kind,
                model_mix=model_mix,
                turns=turns,
                start_ts=start_ts,
                end_ts=end_ts,
                n_turns=len(turns),
                compaction_events=compaction_events,
                max_prefix=max_prefix,
                total_split_cost=total_split_cost,
                cost_state_usd=cost_state_usd,
            )
        )

    return sessions


def price_sessions(sessions: list) -> dict:
    """Aggregate cost/token totals across a list[Session].

    Returns a dict with:
      total_split_cost, input_cost, output_cost, cache_read_cost, cache_write_cost,
      per_model: {model: {turns, input_tokens, output_tokens, cache_read, cache_create_1h,
                           cache_create_5m, split_cost}},
      per_project: {project: {n_sessions, n_turns, split_cost}},
      n_sessions, n_turns, date_range: (min_start_iso, max_end_iso),
      cost_state_usd_sum (sum of Session.cost_state_usd where available, for
        reconciliation against the SPLIT total),
      cost_state_usd_sessions (count of sessions that had a cost-state record).
    """
    total_split_cost = 0.0
    input_cost = output_cost = cache_read_cost = cache_write_cost = 0.0
    per_model: dict = {}
    per_project: dict = {}
    n_turns = 0
    min_start: Optional[datetime] = None
    max_end: Optional[datetime] = None
    cost_state_usd_sum = 0.0
    cost_state_usd_sessions = 0

    for s in sessions:
        n_turns += s.n_turns
        if s.start_ts is not None and (min_start is None or s.start_ts < min_start):
            min_start = s.start_ts
        if s.end_ts is not None and (max_end is None or s.end_ts > max_end):
            max_end = s.end_ts

        if s.cost_state_usd is not None:
            cost_state_usd_sum += s.cost_state_usd
            cost_state_usd_sessions += 1

        proj = per_project.setdefault(s.project, {"n_sessions": 0, "n_turns": 0, "split_cost": 0.0})
        proj["n_sessions"] += 1
        proj["n_turns"] += s.n_turns
        proj["split_cost"] += s.total_split_cost

        for t in s.turns:
            r = base_rate(t.model, t.ts)
            m_input_cost = t.input_tokens * r / 1e6
            m_output_cost = t.output_tokens * OUTPUT_MULT * r / 1e6
            m_read_cost = t.cache_read * READ_MULT * r / 1e6
            m_write_cost = (t.cache_create_1h * WRITE_MULT_1H + t.cache_create_5m * WRITE_MULT_5M) * r / 1e6

            input_cost += m_input_cost
            output_cost += m_output_cost
            cache_read_cost += m_read_cost
            cache_write_cost += m_write_cost
            total_split_cost += t.split_cost()

            pm = per_model.setdefault(
                t.model,
                {
                    "turns": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read": 0,
                    "cache_create_1h": 0,
                    "cache_create_5m": 0,
                    "split_cost": 0.0,
                },
            )
            pm["turns"] += 1
            pm["input_tokens"] += t.input_tokens
            pm["output_tokens"] += t.output_tokens
            pm["cache_read"] += t.cache_read
            pm["cache_create_1h"] += t.cache_create_1h
            pm["cache_create_5m"] += t.cache_create_5m
            pm["split_cost"] += t.split_cost()

    return {
        "total_split_cost": total_split_cost,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "cache_read_cost": cache_read_cost,
        "cache_write_cost": cache_write_cost,
        "per_model": per_model,
        "per_project": per_project,
        "n_sessions": len(sessions),
        "n_turns": n_turns,
        "date_range": (
            min_start.isoformat() if min_start else None,
            max_end.isoformat() if max_end else None,
        ),
        "cost_state_usd_sum": cost_state_usd_sum,
        "cost_state_usd_sessions": cost_state_usd_sessions,
    }


# --- JSON cache encode/decode helpers ----------------------------------------


def sessions_to_json(sessions: list) -> str:
    return json.dumps([s.to_dict() for s in sessions], ensure_ascii=False)


def sessions_from_json(s: str) -> list:
    data = json.loads(s)
    return [Session.from_dict(d) for d in data]


# =============================================================================
# === strategy_base.py (strategy contract + shared helpers) ==================
# =============================================================================


@dataclass
class StrategyResult:
    id: str
    title: str
    tier: str  # "proven" | "estimated" | "flagged"
    confidence: str  # "high" | "medium" | "low"

    # Savings if this strategy were applied ALONE vs the real (unmodified)
    # baseline. Filled by Strategy.analyze() and/or recomputed by stack.py's
    # standalone pass for consistency.
    standalone_saving_usd: float = 0.0
    standalone_saving_tokens: int = 0

    # Savings this strategy contributes ON TOP OF higher-priority strategies
    # already applied in the marginal chain. Filled ONLY by the stacking
    # engine — never set this yourself in analyze().
    marginal_saving_usd: float = 0.0
    marginal_saving_tokens: int = 0

    what: str = ""  # plain-language: what this optimization is
    why: str = ""  # why it costs money today (the mechanism)
    how: str = ""  # how the user applies it MANUALLY — concrete steps/commands
    details: dict = field(default_factory=dict)  # arbitrary drilldown data for the HTML report


class Strategy:
    """Base class every strategy subclasses.

    `priority` is used to order the marginal-stacking chain when the caller
    hasn't already sorted (lower priority number = applied earlier / more
    "foundational"; the stacking engine's defensive sort uses
    (tier_rank, -standalone_saving) so priority is advisory, not
    authoritative).
    """

    id: str = ""
    title: str = ""
    tier: str = "proven"  # "proven" | "estimated" | "flagged"
    priority: int = 0

    def transform(self, sessions: list) -> list:
        """Return a NEW list[Session] with tokens/models adjusted to reflect
        this optimization having been applied throughout.

        MUST deep-copy — never mutate the input list or any Session/Turn in
        it (other strategies and the standalone pass reuse the same input).
        Flagged / narrative-only strategies (tier == "flagged") that have no
        mechanical token effect should return `sessions` transform as an
        identity: `return deep_copy_sessions(sessions)` (or even the input
        list itself, since nothing downstream mutates it) — never raise.
        """
        raise NotImplementedError

    def analyze(self, sessions: list, ctx: "Any") -> StrategyResult:
        """Return the standalone StrategyResult (explanatory text + best-effort
        standalone savings) for this strategy applied to `sessions` alone.

        `ctx` is a BacktestContext — use it for any inputs beyond the session
        list itself (live skill sizes, window, etc).

        The stacking engine will recompute standalone_saving_usd/tokens
        itself for non-flagged strategies (baseline - total_cost(transform(
        sessions))) for consistency, so it's OK (but not required) to leave
        those at 0.0 here and rely on it. marginal_saving_* MUST be left
        untouched — it belongs to the stacking engine.
        """
        raise NotImplementedError


def deep_copy_sessions(sessions: list) -> list:
    """Efficient deep copy of list[Session] via the to_dict()/from_dict()
    round-trip already used for JSON caching. Preferred over copy.deepcopy:
    Session/Turn carry no cyclic references or exotic types, so the
    dict round-trip is both simpler and measurably faster than
    copy.deepcopy's generic reflection for this shape."""
    return [type(s).from_dict(s.to_dict()) for s in sessions]


def total_cost(sessions: list) -> float:
    """Thin wrapper: total SPLIT $ cost across a list[Session]."""
    return price_sessions(sessions)["total_split_cost"]


def total_tokens(sessions: list) -> int:
    """Sum of all billable tokens (input + output + cache_read + cache_create)
    across every turn in every session."""
    total = 0
    for s in sessions:
        for t in s.turns:
            total += (
                t.input_tokens
                + t.output_tokens
                + t.cache_read
                + t.cache_create_1h
                + t.cache_create_5m
            )
    return total


# =============================================================================
# === context.py (BacktestContext + live environment scan) ===================
# =============================================================================


def _char_counts(text: str) -> dict:
    """First non-empty line (treated as the 'description' line for skills'
    SKILL.md frontmatter or just the first content line otherwise) char count
    plus full-file char count."""
    full = len(text)
    desc = 0
    for line in text.splitlines():
        line = line.strip()
        if line:
            desc = len(line)
            break
    return {"desc_chars": desc, "full_chars": full, "est_tokens": full // 4}


def _scan_skill_file(skill_md_path: Path) -> Optional[dict]:
    try:
        if not skill_md_path.is_file():
            return None
        text = skill_md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    counts = _char_counts(text)
    return {
        "name": skill_md_path.parent.name,
        "path": str(skill_md_path),
        **counts,
    }


def _scan_skills_dir(root: Path) -> list:
    out = []
    try:
        if not root.is_dir():
            return out
        for skill_md in root.glob("*/SKILL.md"):
            try:
                info = _scan_skill_file(skill_md)
                if info:
                    out.append(info)
            except Exception:
                continue
    except OSError:
        pass
    return out


def _scan_plugin_skills(plugins_root: Path) -> list:
    """Walk ~/.claude/plugins/**/skills/*/SKILL.md defensively — plugin repo
    layout varies (cache dirs, version subdirs), so glob broadly and skip
    anything that doesn't parse."""
    out = []
    try:
        if not plugins_root.is_dir():
            return out
        for skill_md in plugins_root.glob("**/skills/*/SKILL.md"):
            try:
                info = _scan_skill_file(skill_md)
                if info:
                    info["plugin"] = True
                    out.append(info)
            except Exception:
                continue
    except OSError:
        pass
    return out


def _scan_claude_md(path: Path) -> Optional[dict]:
    try:
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    counts = _char_counts(text)
    return {"path": str(path), **counts}


def _build_live_skills(home: Path, projects_dir: Optional[Path]) -> dict:
    """Defensive, best-effort scan of the live ~/.claude environment. Never
    raises. Returns a dict of raw scan data; later "estimated" strategies
    decide how to use it (e.g. flag oversized SKILL.md description lines
    that get loaded into every system prompt)."""
    result = {
        "skills": [],
        "plugin_skills": [],
        "global_claude_md": None,
        "project_claude_mds": [],
        "scan_errors": [],
    }

    try:
        result["skills"] = _scan_skills_dir(home / ".claude" / "skills")
    except Exception as e:  # pragma: no cover - defensive
        result["scan_errors"].append(f"skills: {e}")

    try:
        result["plugin_skills"] = _scan_plugin_skills(home / ".claude" / "plugins")
    except Exception as e:  # pragma: no cover
        result["scan_errors"].append(f"plugin_skills: {e}")

    try:
        result["global_claude_md"] = _scan_claude_md(home / ".claude" / "CLAUDE.md")
    except Exception as e:  # pragma: no cover
        result["scan_errors"].append(f"global_claude_md: {e}")

    # Project CLAUDE.md files: scan projects_dir's session-owning repos is out
    # of scope here (we don't know repo roots reliably from ~/.claude/projects
    # slugs); instead best-effort check common locations: cwd and any
    # ancestor directories' CLAUDE.md, plus (if projects_dir looks like a
    # real project-index dir) nothing further — keep this defensive and
    # cheap, never crash.
    try:
        cwd = Path.cwd()
        candidates = [cwd] + list(cwd.parents)
        for d in candidates:
            cmd = d / "CLAUDE.md"
            info = _scan_claude_md(cmd)
            if info:
                result["project_claude_mds"].append(info)
    except Exception as e:  # pragma: no cover
        result["scan_errors"].append(f"project_claude_mds: {e}")

    return result


@dataclass
class BacktestContext:
    window: str
    projects_dir: Path
    live_skills: dict = field(default_factory=dict)
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def build_context(window: str, projects_dir: Optional[Path] = None) -> "BacktestContext":
    home = Path.home()
    if projects_dir is None:
        projects_dir = home / ".claude" / "projects"
    projects_dir = Path(projects_dir).expanduser()

    live_skills = {}
    try:
        live_skills = _build_live_skills(home, projects_dir)
    except Exception as e:  # pragma: no cover - absolute last resort
        live_skills = {"scan_errors": [f"fatal: {e}"], "skills": [], "plugin_skills": [],
                        "global_claude_md": None, "project_claude_mds": []}

    return BacktestContext(
        window=window,
        projects_dir=projects_dir,
        live_skills=live_skills,
        now=datetime.now(timezone.utc),
    )


# =============================================================================
# === stack.py (honest marginal-stacking engine + score) ======================
# =============================================================================

_TIER_RANK = {"proven": 0, "estimated": 1, "flagged": 2}


def _grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _sort_key(strat: Strategy, result: StrategyResult):
    # Defensive sort: proven first, then estimated, then flagged; within a
    # tier, largest standalone saving first (applied earliest so the biggest
    # lever isn't starved of marginal credit by a smaller one applied first).
    return (_TIER_RANK.get(strat.tier, 99), -result.standalone_saving_usd)


def run_stack(sessions: list, strategies: list, ctx: Any) -> dict:
    baseline_usd = total_cost(sessions)
    baseline_tokens = total_tokens(sessions)

    # --- standalone pass -----------------------------------------------
    pairs = []  # list[(Strategy, StrategyResult)]
    for strat in strategies:
        res = strat.analyze(sessions, ctx)
        if strat.tier != "flagged":
            transformed = strat.transform(sessions)
            res.standalone_saving_usd = baseline_usd - total_cost(transformed)
            res.standalone_saving_tokens = baseline_tokens - total_tokens(transformed)
        else:
            res.standalone_saving_usd = 0.0
            res.standalone_saving_tokens = 0
        pairs.append((strat, res))

    # Defensive re-sort (caller is expected to have sorted already, but never
    # trust it — a differently-ordered `strategies` list must still produce
    # a deterministic, honest chain).
    pairs.sort(key=lambda p: _sort_key(p[0], p[1]))

    # --- marginal pass (all non-flagged strategies, in order) -----------
    cur = sessions
    for strat, res in pairs:
        if strat.tier == "flagged":
            res.marginal_saving_usd = 0.0
            res.marginal_saving_tokens = 0
            continue
        before_usd = total_cost(cur)
        before_tokens = total_tokens(cur)
        after = strat.transform(cur)
        after_usd = total_cost(after)
        marginal_usd = before_usd - after_usd
        if marginal_usd < 0:
            # Applying this strategy's transform on top of higher-priority
            # strategies already applied would INCREASE cost. Do not apply
            # it — keep `cur` unchanged, report zero marginal, and record why.
            res.marginal_saving_usd = 0.0
            res.marginal_saving_tokens = 0
            res.details["skipped_in_stack"] = {
                "reason": "no marginal benefit after higher-priority strategies",
                "standalone_would_be": marginal_usd,
            }
        else:
            res.marginal_saving_usd = marginal_usd
            res.marginal_saving_tokens = before_tokens - total_tokens(after)
            cur = after

    optimized_usd_all = total_cost(cur)

    # --- separate proven-only chain for the headline/score ---------------
    # Applies the SAME skip logic: a proven strategy whose transform would
    # raise cost on top of the proven chain so far is not applied.
    cur_proven = sessions
    for strat, res in pairs:
        if strat.tier != "proven":
            continue
        before_proven_usd = total_cost(cur_proven)
        candidate = strat.transform(cur_proven)
        if total_cost(candidate) - before_proven_usd < 0:
            cur_proven = candidate
    optimized_usd_proven = total_cost(cur_proven)

    score = 0.0
    if baseline_usd > 0:
        score = max(0.0, min(100.0, optimized_usd_proven / baseline_usd * 100.0))
    grade = _grade(score)

    proven_saved_usd = baseline_usd - optimized_usd_proven
    estimated_additional_usd = optimized_usd_proven - optimized_usd_all

    return {
        "baseline_usd": baseline_usd,
        "optimized_usd_all": optimized_usd_all,
        "optimized_usd_proven": optimized_usd_proven,
        "score": score,
        "grade": grade,
        "results": [res for _, res in pairs],
        "proven_saved_usd": proven_saved_usd,
        "estimated_additional_usd": estimated_additional_usd,
    }


# =============================================================================
# === strat_cache.py (proven cache strategies: keep_warm, autocompact) =======
# =============================================================================

TTL_H = 1.0  # 1h prompt-cache lifetime (main sessions only; see NON_KEEPWARMABLE_KINDS)
PING_H = 55.0 / 60.0  # ping every 55 minutes, matches strategy_poc.py
KEEPWARM_CUTOFF_CANDIDATES = (1, 2, 3, 4, 5, 8, 12, 24)  # hours; blind give-up cutoffs (S2)

# Subagent/workflow_subagent transcripts use a HARDCODED 5m TTL that is not
# user-configurable (no env var / setting changes it) — a keep-warm pinger
# cannot help them. Only "main" transcripts are eligible.
NOT_KEEPWARMABLE_KINDS = {"subagent", "workflow_subagent"}


def _pings_to_span(h: float) -> int:
    return max(1, math.ceil(h / PING_H))


def _blind_gap_cost(gap_h: float, rebuild_tokens: int, r: float, cutoff_h: float) -> tuple[float, bool]:
    """Cost of one gap under a blind fixed give-up cutoff (strategy_poc.py's S2).
    Returns (cost_usd, survived) — survived means the pinger kept the cache
    alive long enough that the turn on return is a cheap read, not a rebuild."""
    if gap_h <= TTL_H:
        return 0.0, True
    read1 = rebuild_tokens * READ_MULT * r / 1e6
    rebuild = rebuild_tokens * WRITE_MULT_1H * r / 1e6
    alive = min(gap_h, cutoff_h)
    pings = _pings_to_span(alive)
    survived = gap_h <= cutoff_h + 1.0
    cost = pings * read1 + (0.0 if survived else rebuild)
    return cost, survived


def _choose_cutoff(sessions: list) -> tuple[Optional[float], float]:
    """Pick the deployable blind cutoff (hours) that maximizes total recovered
    $ across every eligible cache_miss_after_gap turn in `sessions`. Returns
    (best_cutoff_hours, best_saved_usd). (None, 0.0) if there's nothing to
    recover."""
    best_c: Optional[float] = None
    best_saved = 0.0
    for cutoff_h in KEEPWARM_CUTOFF_CANDIDATES:
        saved = 0.0
        for s in sessions:
            for t in s.turns:
                if t.transcript_kind in NOT_KEEPWARMABLE_KINDS:
                    continue
                if not t.cache_miss_after_gap or t.gap_seconds is None:
                    continue
                rebuild_tokens = t.cache_create_1h + t.cache_create_5m
                if rebuild_tokens <= 0:
                    continue
                r = base_rate(t.model, t.ts)
                if r == 0.0:
                    continue
                gap_h = t.gap_seconds / 3600.0
                if gap_h <= TTL_H:
                    continue
                old_cost = rebuild_tokens * WRITE_MULT_1H * r / 1e6
                new_cost, _ = _blind_gap_cost(gap_h, rebuild_tokens, r, cutoff_h)
                saved += old_cost - new_cost
        if best_c is None or saved > best_saved:
            best_c = cutoff_h
            best_saved = saved
    return best_c, best_saved


class KeepWarmStrategy(Strategy):
    id = "keep_warm"
    title = "Keep-warm pinger for idle-gap cache rebuilds"
    tier = "proven"
    priority = 10

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        cutoff_h, _ = _choose_cutoff(out)
        if cutoff_h is None:
            return out
        for s in out:
            for t in s.turns:
                if t.transcript_kind in NOT_KEEPWARMABLE_KINDS:
                    continue
                if not t.cache_miss_after_gap or t.gap_seconds is None:
                    continue
                rebuild_tokens = t.cache_create_1h + t.cache_create_5m
                if rebuild_tokens <= 0:
                    continue
                gap_h = t.gap_seconds / 3600.0
                if gap_h <= TTL_H:
                    continue
                alive = min(gap_h, cutoff_h)
                pings = _pings_to_span(alive)
                survived = gap_h <= cutoff_h + 1.0
                ping_tokens = pings * rebuild_tokens
                # The pinger's periodic reads replace the wasted rebuild write:
                # add the (cheap) ping-read tokens, and if the cache survived
                # to the next turn, the rebuild write itself never happens.
                t.cache_read += ping_tokens
                if survived:
                    t.cache_create_1h = 0
                    t.cache_create_5m = 0
        return out

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        cutoff_h, _ = _choose_cutoff(sessions)

        n_gaps = 0
        tokens_wasted = 0
        per_project: dict = {}
        for s in sessions:
            for t in s.turns:
                if t.transcript_kind in NOT_KEEPWARMABLE_KINDS:
                    continue
                if not t.cache_miss_after_gap or t.gap_seconds is None:
                    continue
                rebuild_tokens = t.cache_create_1h + t.cache_create_5m
                if rebuild_tokens <= 0 or t.gap_seconds / 3600.0 <= TTL_H:
                    continue
                n_gaps += 1
                tokens_wasted += rebuild_tokens
                pp = per_project.setdefault(s.project, {"n_gaps": 0, "tokens_wasted": 0})
                pp["n_gaps"] += 1
                pp["tokens_wasted"] += rebuild_tokens

        what = (
            "A keep-warm pinger periodically re-reads the cached context during idle "
            "gaps so the 1h prompt cache never fully expires, converting an expensive "
            "cold cache REBUILD (a 2.0x cache WRITE of the whole context) into cheap "
            "0.1x cache-READ pings."
        )
        why = (
            "Every main-session turn flagged cache_miss_after_gap paid a full "
            "re-cache because the idle gap since the previous turn exceeded the "
            "active cache TTL and no ping kept it warm. This is real, already-paid "
            "waste in the transcripts, not a projection."
        )
        how = (
            "Run a keep-warm pinger (you've built keep-warm POCs before) that sends "
            "a trivial request against the session roughly every 55 minutes while "
            "you're likely to return, giving up after a blind cutoff of "
            f"{cutoff_h if cutoff_h is not None else 'N/A'}h of inactivity (the cutoff that "
            "empirically recovers the most $ on this data without over-pinging dead "
            "sessions). Alternatively/additionally, set ENABLE_PROMPT_CACHING_1H=1 to "
            "ensure the main session is on the 1h TTL cache (not 5m) so there is more "
            "room for the pinger to work. IMPORTANT: this only helps MAIN sessions — "
            "subagent and workflow_subagent transcripts are hardcoded to a 5-minute "
            "TTL by Claude Code itself, not user-configurable, so they are excluded "
            "here and a pinger cannot recover their gap waste."
        )

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="high",
            what=what,
            why=why,
            how=how,
            details={
                "chosen_strategy": f"S2 blind fixed cutoff, {cutoff_h}h" if cutoff_h is not None else "n/a",
                "n_gaps_recovered": n_gaps,
                "tokens_rebuilt_wasted": tokens_wasted,
                "per_project": per_project,
                "excluded_kinds": sorted(NOT_KEEPWARMABLE_KINDS),
            },
        )


# Candidate threshold multipliers over the session's own observed/measured
# compaction threshold. `None` sentinel = "never compact this session".
_CANDIDATE_MULTIPLIERS = (1.5, 2.0, None)


def _turn_new_tokens(t: Turn) -> int:
    """Tokens newly added this turn (not already cached): input + cache_creation."""
    return t.input_tokens + t.cache_create_1h + t.cache_create_5m


def _simulate_threshold_cost(
    turns: list,
    threshold: Optional[float],
    summary_size: float,
    reset_to: float,
    base_tokens: float,
) -> tuple[float, list]:
    """Re-implementation of autocompact_poc.py's simulate_threshold, using
    date-aware base_rate/READ_MULT/WRITE_MULT_5M/OUTPUT_MULT so it's
    consistent with the rest of this pipeline's pricing. `threshold=None`
    means never compact. Returns (total_cost_usd, per_turn_records) where
    each per_turn_record is enough to rebuild a synthetic Turn later."""
    C = float(base_tokens)
    total = 0.0
    records = []
    for t in turns:
        new = _turn_new_tokens(t)
        C += new
        r = base_rate(t.model, t.ts)
        read_rate = r * READ_MULT
        write_rate = r * WRITE_MULT_5M
        output_rate = r * OUTPUT_MULT

        read_tok = C
        create_tok = new
        out_tok = t.output_tokens
        total += (C * read_rate + new * write_rate + t.output_tokens * output_rate) / 1e6

        compacted = threshold is not None and C >= threshold
        if compacted:
            read_tok += C
            create_tok += summary_size
            out_tok += summary_size
            total += (C * read_rate + summary_size * output_rate + summary_size * write_rate) / 1e6
            C = float(reset_to)

        records.append(
            {
                "model": t.model,
                "ts": t.ts,
                "transcript_kind": t.transcript_kind,
                "gap_seconds": t.gap_seconds,
                "cache_read": int(round(read_tok)),
                "cache_create_5m": int(round(create_tok)),
                "output_tokens": int(round(out_tok)),
                "is_compaction": compacted,
            }
        )
    return total, records


def _records_to_turns(records: list) -> list:
    turns = []
    for rec in records:
        turns.append(
            Turn(
                model=rec["model"],
                ts=rec["ts"],
                input_tokens=0,
                output_tokens=rec["output_tokens"],
                cache_read=rec["cache_read"],
                cache_create_1h=0,
                cache_create_5m=rec["cache_create_5m"],
                prefix_tokens=rec["cache_read"] + rec["cache_create_5m"],
                gap_seconds=rec["gap_seconds"],
                cache_miss_after_gap=False,
                transcript_kind=rec["transcript_kind"],
                is_compaction=rec["is_compaction"],
            )
        )
    return turns


def _best_threshold_for_session(s: Session) -> Optional[dict]:
    """For one session that actually compacted, find whether a higher
    threshold (or no compaction) would have been cheaper, using ONLY what we
    can reconstruct from its own compactMetadata events. Returns None if we
    can't reconstruct reliably or nothing beats reality."""
    events = [e for e in s.compaction_events if e.get("preTokens")]
    if not events:
        return None

    pre_vals = [e["preTokens"] for e in events if e.get("preTokens")]
    post_vals = [e["postTokens"] for e in events if e.get("postTokens")]
    if not pre_vals or not post_vals:
        return None

    t_current = sum(pre_vals) / len(pre_vals)
    summary_size = sum(post_vals) / len(post_vals)
    reset_to = summary_size

    turns = s.turns
    if not turns:
        return None
    base_tokens = max(0, turns[0].cache_read)

    reality_cost, _ = _simulate_threshold_cost(turns, t_current, summary_size, reset_to, base_tokens)
    if reality_cost <= 0:
        return None

    observed_max_prefix = max((t.prefix_tokens for t in turns), default=0)

    best_cost = reality_cost
    best_T = t_current
    best_records = None
    for mult in _CANDIDATE_MULTIPLIERS:
        cand_T = None if mult is None else t_current * mult
        # Skip candidates that would extrapolate wildly beyond anything ever
        # observed in this session — we can't validate those reconstructions.
        if cand_T is not None and cand_T > observed_max_prefix * 3:
            continue
        cost, records = _simulate_threshold_cost(turns, cand_T, summary_size, reset_to, base_tokens)
        if cost < best_cost - 1e-9:
            best_cost = cost
            best_T = cand_T
            best_records = records

    if best_records is None:
        return None  # nothing beat reality -> leave session unchanged

    return {
        "reality_cost": reality_cost,
        "best_cost": best_cost,
        "saved": reality_cost - best_cost,
        "current_threshold": t_current,
        "recommended_threshold": best_T,
        "records": best_records,
        "n_real_compactions": len(events),
    }


class AutocompactStrategy(Strategy):
    id = "autocompact"
    title = "Tune (usually raise, or disable) the auto-compact threshold"
    tier = "proven"
    priority = 20

    def _sessions_to_fix(self, sessions: list) -> dict:
        """session_id -> best-threshold result, for every session where a
        higher/no threshold is reconstructibly cheaper."""
        fixes = {}
        for s in sessions:
            if s.transcript_kind != "main" or not s.compaction_events:
                continue
            res = _best_threshold_for_session(s)
            if res is not None:
                fixes[s.session_id] = res
        return fixes

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        fixes = self._sessions_to_fix(out)
        for s in out:
            fix = fixes.get(s.session_id)
            if fix is None:
                continue
            s.turns = _records_to_turns(fix["records"])
            s.n_turns = len(s.turns)
        return out

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        n_compacted = sum(1 for s in sessions if s.transcript_kind == "main" and s.compaction_events)
        fixes = self._sessions_to_fix(sessions)
        n_helps = len(fixes)
        total_saved = sum(f["saved"] for f in fixes.values())

        thresholds = []
        for sid, f in fixes.items():
            thresholds.append(
                {
                    "session_id": sid,
                    "current_threshold": round(f["current_threshold"]),
                    "recommended_threshold": (
                        "never" if f["recommended_threshold"] is None else round(f["recommended_threshold"])
                    ),
                    "saved_usd": round(f["saved"], 4),
                }
            )
        thresholds.sort(key=lambda r: -r["saved_usd"])

        what = (
            "Tune the auto-compact context-size threshold on sessions that already "
            "compacted, instead of leaving Claude Code's default. The prior empirical "
            "A/B on this project found compacting usually COSTS more on growing "
            "workloads, so the fix here is to compact LATER (raise the threshold) or "
            "not at all for a session that keeps growing — never 'compact more'."
        )
        why = (
            "Compacting is not free: it pays one full cache READ of the current "
            "context to summarize it, plus generating the summary (5x output rate) "
            "and re-caching the smaller base at a 2.0x/1.25x cache WRITE. If the "
            "session keeps growing after compaction, that re-cache-at-write-rate cost "
            "often outweighs the cheaper 0.1x reads the smaller context enables "
            "afterward."
        )
        how = (
            "For the sessions listed in details.thresholds, raise the auto-compact "
            "threshold (Claude Code's `/autocompact <bigger value>` or a higher "
            "--autocompact value) toward the recommended figure, or disable "
            "auto-compact for that class of session entirely if 'never' is "
            "recommended. This only helps sessions that grow-then-continue in a "
            "single conversation; it does NOT help a session that would otherwise "
            "blow through the context limit and fail outright — leave those "
            "compacting as-is."
        )

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="medium",
            what=what,
            why=why,
            how=how,
            details={
                "n_sessions_compacted": n_compacted,
                "n_where_tuning_helps": n_helps,
                "recache_waste_usd": round(total_saved, 4),
                "thresholds": thresholds[:25],
            },
        )


def _get_strategies_cache() -> list:
    return [KeepWarmStrategy(), AutocompactStrategy()]


# =============================================================================
# === strat_behavior.py (behavioral: redundant_reads, long_sessions) =========
# =============================================================================

_CONTENT_CACHE: dict = {}  # path str -> scan result dict

_READ_LIKE_TOOLS = {"Read", "Grep", "Glob", "cat", "NotebookRead"}
_EDIT_LIKE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def _tool_target(name: str, tool_input: dict) -> Optional[str]:
    """Best-effort 'what file/thing did this tool touch' key."""
    if not isinstance(tool_input, dict):
        return None
    for k in ("file_path", "path", "notebook_path"):
        v = tool_input.get(k)
        if isinstance(v, str) and v:
            return v
    # Grep/Glob without an explicit path often scope by pattern alone —
    # treat the pattern as the key (still catches "grepped the same thing
    # twice"), scoped by tool name so Grep 'foo' != Glob 'foo'.
    pat = tool_input.get("pattern")
    if isinstance(pat, str) and pat:
        return f"{name}:{pat}"
    return None


def _estimate_result_tokens(result_content: Any) -> int:
    """Approximate the token payload of a tool_result. Conservative fallback
    of 500 tokens (~2KB) when no result content is found (e.g. truncated
    transcript, or the tool_result record wasn't captured)."""
    if result_content is None:
        return 500
    if isinstance(result_content, str):
        return max(1, len(result_content) // 4)
    if isinstance(result_content, list):
        chars = 0
        for block in result_content:
            if isinstance(block, dict):
                t = block.get("text")
                if isinstance(t, str):
                    chars += len(t)
        return max(1, chars // 4) if chars else 500
    return 500


def _scan_session_content(path_str: str) -> dict:
    """Parse one transcript file once, returning:
      - n_events: number of assistant turn-groups seen (for index->fraction
        mapping onto Session.turns, since global cross-file dedup can make
        counts differ slightly from what we see file-locally)
      - redundant_reads: list of {tool, target, event_idx, wasted_tokens}
        for each 2nd+ read/grep/glob of the same target with no edit to that
        target in between
    """
    cached = _CONTENT_CACHE.get(path_str)
    if cached is not None:
        return cached

    path = Path(path_str)
    groups: dict = {}  # key -> {"order": int, tool_uses: [...]}
    order_counter = 0
    tool_use_id_to_target: dict = {}
    tool_result_tokens: dict = {}  # tool_use_id -> estimated result tokens

    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                rtype = rec.get("type")
                message = rec.get("message") or {}
                content = message.get("content")
                if not isinstance(content, list):
                    continue

                if rtype == "assistant":
                    key = rec.get("requestId") or message.get("id")
                    if key is None:
                        order_counter += 1
                        key = ("_ungrouped", order_counter)
                    grp = groups.get(key)
                    if grp is None:
                        order_counter += 1
                        grp = {"order": order_counter, "tool_uses": []}
                        groups[key] = grp
                    for block in content:
                        if not isinstance(block, dict) or block.get("type") != "tool_use":
                            continue
                        name = block.get("name") or ""
                        tool_input = block.get("input") or {}
                        target = _tool_target(name, tool_input)
                        tuid = block.get("id")
                        if tuid and target:
                            tool_use_id_to_target[tuid] = (name, target)
                        grp["tool_uses"].append(
                            {"name": name, "target": target, "tool_use_id": tuid, "event_order": grp["order"]}
                        )

                elif rtype == "user":
                    for block in content:
                        if not isinstance(block, dict) or block.get("type") != "tool_result":
                            continue
                        tuid = block.get("tool_use_id")
                        if tuid:
                            tool_result_tokens[tuid] = _estimate_result_tokens(block.get("content"))
    except OSError:
        result = {"n_events": 0, "redundant_reads": []}
        _CONTENT_CACHE[path_str] = result
        return result

    # Flatten tool_uses in event order.
    flat_events = []
    for grp in groups.values():
        flat_events.extend(grp["tool_uses"])
    flat_events.sort(key=lambda e: e["event_order"])

    n_events = max((e["event_order"] for e in flat_events), default=0)

    seen_reads: dict = {}  # target -> last read event_order
    edited_at: dict = {}  # target -> last edit event_order
    redundant: list = []

    for ev in flat_events:
        name = ev["name"]
        target = ev["target"]
        if target is None:
            continue
        if name in _EDIT_LIKE_TOOLS:
            edited_at[target] = ev["event_order"]
            # An edit doesn't itself count as a "read", but it does clear
            # the prior read as legitimately invalidated going forward.
            continue
        if name not in _READ_LIKE_TOOLS:
            continue

        last_read = seen_reads.get(target)
        last_edit = edited_at.get(target)
        if last_read is not None and (last_edit is None or last_edit < last_read):
            # Same target read again with no intervening edit -> redundant.
            wasted = _estimate_result_tokens(None)
            if ev["tool_use_id"] and ev["tool_use_id"] in tool_result_tokens:
                wasted = tool_result_tokens[ev["tool_use_id"]]
            redundant.append(
                {
                    "tool": name,
                    "target": target,
                    "event_idx": ev["event_order"],
                    "wasted_tokens": wasted,
                }
            )
        seen_reads[target] = ev["event_order"]

    result = {"n_events": n_events, "redundant_reads": redundant}
    _CONTENT_CACHE[path_str] = result
    return result


class RedundantReadsStrategy(Strategy):
    id = "redundant_reads"
    title = "Redundant re-reads bloat context"
    tier = "proven"
    priority = 40

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        for s in out:
            scan = _scan_session_content(s.path)
            redundant = scan["redundant_reads"]
            n_events = scan["n_events"]
            if not redundant or n_events <= 0 or not s.turns:
                continue

            n_turns = len(s.turns)
            for r in redundant:
                # Map this transcript-local event index onto our turn list by
                # fraction of file progress (n_events counts every assistant
                # turn-group in THIS file; global cross-file dedup can drop a
                # handful of turns, so we use a fraction rather than a direct
                # index to stay robust to that skew).
                frac = min(1.0, r["event_idx"] / n_events)
                target_idx = min(n_turns - 1, int(round(frac * (n_turns - 1))))

                affected = s.turns[target_idx:]
                range_sum = sum(t.cache_read for t in affected)
                if range_sum <= 0:
                    continue
                waste = min(r["wasted_tokens"], range_sum)  # never remove more than exists
                if waste <= 0:
                    continue
                for t in affected:
                    if t.cache_read <= 0:
                        continue
                    share = waste * (t.cache_read / range_sum)
                    t.cache_read = max(0, t.cache_read - int(round(share)))
        return out

    def analyze(self, sessions: list, ctx: "Any") -> StrategyResult:
        n_sessions_affected = 0
        total_wasted_tokens = 0
        offenders: dict = {}  # (project, target) -> {count, wasted}

        for s in sessions:
            scan = _scan_session_content(s.path)
            redundant = scan["redundant_reads"]
            if not redundant:
                continue
            n_sessions_affected += 1
            for r in redundant:
                total_wasted_tokens += r["wasted_tokens"]
                key = (s.project, r["target"])
                agg = offenders.setdefault(key, {"path": r["target"], "project": s.project, "read_count": 0, "wasted_tokens": 0})
                agg["read_count"] += 1
                agg["wasted_tokens"] += r["wasted_tokens"]

        top_offenders = sorted(offenders.values(), key=lambda o: -o["wasted_tokens"])[:15]

        result = StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="medium",
        )
        result.what = (
            "The same file (or the same Grep/Glob target) gets re-read 2+ times within a single "
            "session with no edit in between."
        )
        result.why = (
            "Every Read/Grep tool_result gets appended to context and never leaves it for the rest "
            "of the session. A plain re-read of unchanged content re-pays for tokens that were "
            "already sitting in cache, and inflates the cache_read bill of every subsequent turn "
            "that carries it forward. Conservative model: we count the redundant read's own payload "
            "once as wasted, spread proportionally across the cache_read of turns from that point "
            "forward (not compounded/duplicated downstream)."
        )
        result.how = (
            "Manual steps: (1) before re-reading a file, check whether it's already in context from "
            "earlier in the session — if so, just refer back to it. (2) Use targeted reads (Read with "
            "offset/limit, or a narrower Grep) instead of re-reading a whole file you've already seen. "
            "(3) If you need to recall something from much earlier in a long session, use a recall/notes "
            "mechanism instead of re-Grepping the codebase. (4) Follow a diagnose-once/implement pattern: "
            "read a file fully the first time, then only re-read the specific hunk you're editing."
        )
        result.details = {
            "n_sessions_affected": n_sessions_affected,
            "n_sessions_total": len(sessions),
            "total_wasted_tokens": total_wasted_tokens,
            "top_offenders": top_offenders,
        }
        return result


BLOAT_THRESHOLD_TOKENS = 200_000  # justified below in analyze()/report
RESET_FLOOR_TOKENS = 75_000  # ~ the median session's peak context (max_prefix)


class LongSessionsStrategy(Strategy):
    id = "long_sessions"
    title = "Session-length degradation (proven*: mechanical cache_read part only)"
    tier = "proven"
    priority = 41

    def _bloat_turn_indices(self, s) -> list:
        return [i for i, t in enumerate(s.turns) if t.prefix_tokens > BLOAT_THRESHOLD_TOKENS]

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        for s in out:
            bloat_idx = self._bloat_turn_indices(s)
            if not bloat_idx:
                continue
            for i in bloat_idx:
                t = s.turns[i]
                # Cap the portion of context re-read from cache at the reset
                # floor: a /clear + handoff at the threshold would still
                # carry RESET_FLOOR_TOKENS of working context, not the full
                # bloated prefix. Only cache_read is touched — cache_create
                # and input/output reflect real new work this turn and are
                # left untouched (conservative: we don't claim those would
                # shrink too).
                if t.cache_read > RESET_FLOOR_TOKENS:
                    t.cache_read = RESET_FLOOR_TOKENS
        return out

    def analyze(self, sessions: list, ctx: "Any") -> StrategyResult:
        worst = []
        n_sessions_over = 0
        for s in sessions:
            bloat_idx = self._bloat_turn_indices(s)
            if not bloat_idx:
                continue
            n_sessions_over += 1
            before = total_cost([s])
            after = total_cost(self.transform([s]))
            worst.append(
                {
                    "session_id": s.session_id,
                    "project": s.project,
                    "n_turns": s.n_turns,
                    "n_bloat_turns": len(bloat_idx),
                    "max_prefix": s.max_prefix,
                    "duration_hours": round(s.duration_hours, 2),
                    "est_recoverable_usd": round(before - after, 4),
                }
            )
        worst.sort(key=lambda w: -w["est_recoverable_usd"])
        worst = worst[:15]

        total_recoverable = sum(w["est_recoverable_usd"] for w in worst)
        top_share = (worst[0]["est_recoverable_usd"] / total_recoverable) if (worst and total_recoverable) else 0.0
        concentrated = top_share > 0.85
        confidence = "low" if concentrated else "medium"

        result = StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence=confidence,
        )
        result.what = (
            "Sessions that grow far past a reasonable working-context size carry that huge context "
            "on every remaining turn, inflating cache_read cost turn after turn (and, unmeasured "
            "here, degrading answer quality via more retries/rework)."
        )
        result.why = (
            f"Threshold: prefix_tokens > {BLOAT_THRESHOLD_TOKENS:,} marks a 'bloat turn'. Chosen from "
            "the 7d data distribution: only ~1% of sessions (2 of 221 in this window) ever cross "
            "200k context, but those sessions are pathologically long (thousands of turns each) and "
            "account for a large share of turns above that line — i.e. this threshold isolates the "
            "genuine long-runner outliers rather than penalizing normal sessions (median session "
            "max_prefix in this window is ~74k, p90 is ~133k). Reset floor: "
            f"{RESET_FLOOR_TOKENS:,} tokens, chosen as roughly the median session's peak working "
            "context (~74k rounded up) — i.e. what a /clear + handoff note would still carry, not zero. "
            "We only cap cache_read on bloat turns (real new input/output/cache_create for that turn "
            "is left untouched), which is a conservative lower bound on the recoverable cost — it "
            "ignores the (real but unquantified) quality-degradation/rework cost of long sessions."
        )
        result.how = (
            "Manual steps: (1) watch context size (few status lines/telemetry show it) and /clear at "
            "natural task boundaries instead of letting one session run for thousands of turns. "
            "(2) Before clearing, write a short handoff note (what's done, what's next, key file "
            "paths/decisions) so the next session starts with a small, deliberate working set instead "
            "of nothing. (3) Use a recall/memory tool to restore only what's needed for the next task, "
            "not the entire prior transcript. (4) Start a fresh session per distinct task rather than "
            "accreting unrelated work into one long-running session."
        )
        result.details = {
            "threshold_tokens": BLOAT_THRESHOLD_TOKENS,
            "reset_floor_tokens": RESET_FLOOR_TOKENS,
            "n_sessions_over_threshold": n_sessions_over,
            "n_sessions_total": len(sessions),
            "worst_offenders": worst,
            "concentration": {
                "top_share": round(top_share, 4),
                "flagged": concentrated,
                "note": (
                    f"{top_share:.0%} of this saving comes from a single session; "
                    "not a generalizable pattern across the fleet."
                    if concentrated
                    else f"Top session accounts for {top_share:.0%} of this saving."
                ),
            },
        }
        return result


def _get_strategies_behavior() -> list:
    return [RedundantReadsStrategy(), LongSessionsStrategy()]


# =============================================================================
# === strat_estimated.py (estimated strategies + one flagged narrative) ======
# =============================================================================

TRIM_FRACTION_ASSUMED = 0.6  # assume the user hides 60% of skills they didn't touch this window
CATALOG_TOKENS_PER_SKILL_OVERHEAD = 0  # catalog cost is entirely desc_chars/4 (name+desc line)

# Memoized re-scan of each SKILL.md's real frontmatter `description:` field.
# context's `desc_chars` is only the char-count of the file's first
# non-empty line (usually the "---" frontmatter fence, or "name: foo") —
# NOT the description, which is what's actually injected into the skill
# catalog shown to the model on every prompt.
_SKILL_DESC_CACHE: dict = {}


def _extract_frontmatter_description(skill_md_path: str) -> str:
    """Best-effort YAML frontmatter `description:` extractor. Handles the
    three shapes seen in the wild: a plain single-line value, a quoted
    single-line value ('...' or "..."), and a block scalar (`|` or `>`)
    spanning multiple indented lines. Never raises; returns "" on any
    problem so the caller can fall back gracefully."""
    if skill_md_path in _SKILL_DESC_CACHE:
        return _SKILL_DESC_CACHE[skill_md_path]
    desc = ""
    try:
        text = Path(skill_md_path).read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if lines and lines[0].strip() == "---":
            end = len(lines)
            for i in range(1, len(lines)):
                if lines[i].strip() == "---":
                    end = i
                    break
            fm_lines = lines[1:end]
            for i, line in enumerate(fm_lines):
                m = re.match(r"^description:\s*(.*)$", line)
                if not m:
                    continue
                val = m.group(1).strip()
                if val in (">", "|", ">-", "|-", ">+", "|+"):
                    block = []
                    base_indent = None
                    for l2 in fm_lines[i + 1:]:
                        if not l2.strip():
                            continue
                        indent = len(l2) - len(l2.lstrip())
                        if base_indent is None:
                            base_indent = indent
                        if indent < base_indent or indent == 0:
                            break
                        block.append(l2.strip())
                    desc = " ".join(block)
                else:
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    desc = val
                break
    except OSError:
        desc = ""
    _SKILL_DESC_CACHE[skill_md_path] = desc
    return desc


def _catalog_tokens_per_prompt(ctx) -> tuple[float, list[dict], dict]:
    """Sum realistic name+description tokens across every personal + plugin
    skill = the catalog tax injected into every single prompt. Re-scans each
    SKILL.md's frontmatter directly (see _extract_frontmatter_description)
    rather than trusting context.py's `desc_chars`, which is only a
    first-line char-count and undercounts real (often multi-line, verbose)
    descriptions by 1-2 orders of magnitude."""
    skills = list(ctx.live_skills.get("skills", [])) + list(ctx.live_skills.get("plugin_skills", []))
    total_catalog_tokens = 0.0
    per_skill = []
    for s in skills:
        name = s.get("name") or ""
        path = s.get("path")
        desc = _extract_frontmatter_description(path) if path else ""
        if not desc:
            # fall back to context.py's char count if we couldn't parse frontmatter
            desc_chars = s.get("desc_chars", 0)
        else:
            desc_chars = len(desc)
        # catalog line is roughly "name: description" per skill
        line_tokens = (len(name) + desc_chars + 2) / 4.0
        total_catalog_tokens += line_tokens
        per_skill.append({"name": name, "desc_tokens": round(line_tokens, 1), "plugin": s.get("plugin", False)})

    biggest_out = sorted(per_skill, key=lambda s: s["desc_tokens"], reverse=True)[:15]
    meta = {
        "n_personal_skills": len(ctx.live_skills.get("skills", [])),
        "n_plugin_skills": len(ctx.live_skills.get("plugin_skills", [])),
        "global_claude_md_tokens": (ctx.live_skills.get("global_claude_md") or {}).get("est_tokens"),
        "project_claude_mds": [
            {"path": p.get("path"), "est_tokens": p.get("est_tokens")}
            for p in ctx.live_skills.get("project_claude_mds", [])
        ],
    }
    return total_catalog_tokens, biggest_out, meta


class PreambleTrimStrategy(Strategy):
    id = "preamble_trim"
    title = "Preamble / skill-visibility trim"
    tier = "estimated"
    priority = 10

    def __init__(self):
        self._last_details = {}

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        tokens_saved_per_prompt = self._last_details.get("est_tokens_saved_per_prompt", 0)
        if tokens_saved_per_prompt <= 0:
            return out
        for s in out:
            for i, t in enumerate(s.turns):
                if i == 0:
                    # first turn pays the whole preamble as cache_create
                    if t.cache_create_1h > 0:
                        t.cache_create_1h = max(0, t.cache_create_1h - int(tokens_saved_per_prompt))
                    elif t.cache_create_5m > 0:
                        t.cache_create_5m = max(0, t.cache_create_5m - int(tokens_saved_per_prompt))
                else:
                    # every subsequent turn re-reads the (now smaller) preamble
                    t.cache_read = max(0, t.cache_read - int(tokens_saved_per_prompt))
        return out

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        # Measure current preamble tax (context, not the saving itself):
        # first-turn cache_create across all sessions = the proven tax magnitude.
        first_turn_create_tokens = 0
        first_turn_create_cost = 0.0
        reread_tokens = 0
        reread_cost = 0.0
        for s in sessions:
            for i, t in enumerate(s.turns):
                r = base_rate(t.model, t.ts)
                if i == 0:
                    first_turn_create_tokens += t.cache_create_1h + t.cache_create_5m
                    first_turn_create_cost += (t.cache_create_1h * 2.0 + t.cache_create_5m * 1.25) * r / 1e6
                else:
                    reread_tokens += t.cache_read
                    reread_cost += t.cache_read * 0.1 * r / 1e6

        catalog_tokens_per_prompt, biggest, meta = _catalog_tokens_per_prompt(ctx)
        tokens_saved_per_prompt = catalog_tokens_per_prompt * TRIM_FRACTION_ASSUMED

        n_sessions = len(sessions)
        # Catalog tokens are static content injected once per session (paid as
        # part of the first-turn cache_create); bound the irreducible portion
        # (system prompt + tool schemas, which this module cannot decompose
        # further) as everything else in that first-turn cache_create total.
        catalog_tokens_total_7d = catalog_tokens_per_prompt * n_sessions
        irreducible_preamble_tokens_bound = max(0, first_turn_create_tokens - catalog_tokens_total_7d)

        self._last_details = {
            "assumed_trim_fraction": TRIM_FRACTION_ASSUMED,
            "catalog_tokens_per_prompt_before": round(catalog_tokens_per_prompt, 1),
            "est_tokens_saved_per_prompt": round(tokens_saved_per_prompt, 1),
            "catalog_recount_method": (
                "The naive desc_chars metric is only the SKILL.md's first non-empty line char-count "
                "(often the '---' frontmatter fence or the 'name:' line, not the description); this "
                "strategy re-scans every enabled skill's SKILL.md frontmatter 'description:' field "
                "directly (single-line, quoted, and '|'/'>' block-scalar forms) and sums realistic "
                "name+description tokens per catalog line."
            ),
            "proven_preamble_tax_usd_7d": round(first_turn_create_cost + reread_cost, 4),
            "proven_first_turn_create_tokens": first_turn_create_tokens,
            "proven_first_turn_create_cost_usd": round(first_turn_create_cost, 4),
            "proven_reread_tokens": reread_tokens,
            "proven_reread_cost_usd": round(reread_cost, 4),
            "catalog_tokens_total_7d_est": round(catalog_tokens_total_7d, 1),
            "irreducible_preamble_tokens_bound_7d": round(irreducible_preamble_tokens_bound, 1),
            "irreducible_preamble_note": (
                "Bound only, not measured: total first-turn cache_create tokens minus the estimated "
                "skill-catalog tokens. Whatever remains is system prompt + tool schemas + CLAUDE.md, "
                "which this strategy cannot decompose further from transcripts alone."
            ),
            "biggest_desc_skills_trim_candidates": biggest,
            **meta,
        }

        what = (
            f"Trim the always-loaded skill catalog + bloated CLAUDE.md. ASSUMPTION STATED: "
            f"if you hide {TRIM_FRACTION_ASSUMED*100:.0f}% of the skills you didn't touch this window "
            f"(catalog is currently ~{catalog_tokens_per_prompt:.0f} tokens/prompt across "
            f"{meta['n_personal_skills']} personal + {meta['n_plugin_skills']} plugin skills), "
            f"the catalog shrinks by ~{tokens_saved_per_prompt:.0f} tokens on every single prompt."
        )
        why = (
            "Every session pays to cache the system prompt + tool schemas + skills catalog + CLAUDE.md "
            "on the first turn (cache_create), then re-reads that same preamble on every subsequent turn "
            f"(cache_read). Proven tax over this window: ${first_turn_create_cost + reread_cost:.2f} "
            f"({first_turn_create_tokens:,} first-turn cache_create tokens + {reread_tokens:,} cache_read tokens)."
        )
        how = (
            "MANUAL steps: (1) move rarely-used skills out of the always-loaded set — disable unused plugins "
            "in `claude plugin`, or delete/relocate personal SKILL.md dirs you haven't used. "
            "(2) Use progressive disclosure: keep each SKILL.md's frontmatter description minimal (that's what's "
            "injected into every prompt's catalog) and push detail into linked files loaded on demand. "
            "(3) Trim ~/.claude/CLAUDE.md and project CLAUDE.md to essentials only — every line is re-read every turn. "
            "(4) Move MCP servers with huge tool schemas to on-demand/deferred loading. "
            f"Top trim candidates by description size: {', '.join(b['name'] for b in biggest[:8])}."
        )

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="medium",
            what=what,
            why=why,
            how=how,
            details=self._last_details,
        )


# Stated heuristic: a turn is a downgrade CANDIDATE if it is a subagent-kind
# transcript turn, OR its output is small (<= 800 output tokens, i.e. a short,
# mechanical reply) on a non-subagent turn. We NEVER downgrade the main-thread
# turn with the largest output in a session (assume that's the "real" reasoning
# turn). Opus->Sonnet only (never ->Haiku, to stay conservative) since we can't
# verify task difficulty from tokens alone.
SMALL_OUTPUT_TOKENS_THRESHOLD = 800


class ModelRoutingStrategy(Strategy):
    id = "model_routing"
    title = "Cheaper-model routing"
    tier = "estimated"
    priority = 20

    def _is_candidate(self, s, t) -> bool:
        if "opus" not in (t.model or "").lower():
            return False
        if s.transcript_kind and s.transcript_kind != "main":
            return True
        if t.output_tokens <= SMALL_OUTPUT_TOKENS_THRESHOLD:
            return True
        return False

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        for s in out:
            for t in s.turns:
                if self._is_candidate(s, t):
                    t.model = re.sub(r"opus[-\w]*", "claude-sonnet-5", t.model, flags=re.IGNORECASE)
        return out

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        n_downgraded = 0
        by_project: dict = defaultdict(lambda: {"n": 0, "cost": 0.0})
        cost_by_model_before: dict = defaultdict(float)
        for s in sessions:
            for t in s.turns:
                r = base_rate(t.model, t.ts)
                turn_cost = (
                    t.input_tokens * r
                    + (t.cache_create_1h * 2.0 + t.cache_create_5m * 1.25) * r
                    + t.cache_read * 0.1 * r
                    + t.output_tokens * 5.0 * r
                ) / 1e6
                cost_by_model_before["opus" if "opus" in (t.model or "").lower() else "other"] += turn_cost
                if self._is_candidate(s, t):
                    n_downgraded += 1
                    by_project[s.project]["n"] += 1
                    by_project[s.project]["cost"] += turn_cost

        top_projects = sorted(by_project.items(), key=lambda kv: kv[1]["cost"], reverse=True)[:10]

        details = {
            "assumed_rule": (
                "Downgrade Opus->Sonnet on: (a) any turn in a subagent/workflow_subagent transcript, "
                f"or (b) a main-thread turn with output_tokens <= {SMALL_OUTPUT_TOKENS_THRESHOLD}. "
                "Never downgrade the largest-output turn's model to Haiku (too aggressive/unverifiable); "
                "only Opus->Sonnet, one step down, conservative."
            ),
            "n_turns_downgraded": n_downgraded,
            "cost_by_model_before_usd": {k: round(v, 4) for k, v in cost_by_model_before.items()},
            "top_projects_by_downgraded_cost": [
                {"project": p, "n_turns": v["n"], "cost_usd": round(v["cost"], 4)} for p, v in top_projects
            ],
        }

        what = (
            f"Route mechanical/subagent Opus turns to Sonnet. ASSUMPTION STATED: a turn is a downgrade "
            f"candidate if it runs in a subagent transcript, or (on the main thread) produces "
            f"<= {SMALL_OUTPUT_TOKENS_THRESHOLD} output tokens — a proxy for 'simple enough not to need Opus'. "
            f"{n_downgraded} turns matched this window."
        )
        why = (
            "Opus dominates spend but not every Opus turn needs Opus-level reasoning — subagent busywork and "
            "short mechanical replies are the cheapest, most defensible candidates to move down a tier."
        )
        how = (
            "MANUAL steps: use /model to set a cheaper default (Sonnet) and escalate to Opus only for hard "
            "reasoning turns; route subagent/background work to Sonnet or Haiku explicitly when spawning agents; "
            "review the top projects below and set per-project model defaults."
        )

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="low",
            what=what,
            why=why,
            how=how,
            details=details,
        )


RECOVER_FRACTION_ASSUMED = 0.7  # codifying a repeated flow recovers 70% of its LLM cost on repeats
MIN_CLUSTER_SIZE = 3


_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)

# Text that shows up as a `type=="user"` record but is not a genuine human
# prompt: harness-injected scaffolding, tool results, interrupts, etc.
_SKIP_PREFIXES = (
    "<command-name>",
    "<local-command",
    "caveat:",
    "[request interrupted",
)


def _normalize_prompt(text: str) -> str:
    text = text.lower()
    text = _UUID_RE.sub(" ", text)  # strip UUIDs
    text = re.sub(r"[/\\][\w./-]+", " ", text)  # strip paths
    text = re.sub(r"\d+", " ", text)  # strip numbers
    text = re.sub(r"[^\w\s]", " ", text)  # strip punctuation
    tokens = text.split()
    return " ".join(tokens[:20])


_FIRST_USER_TEXT_CACHE: dict = {}


def _extract_text_from_content(content) -> str:
    """Pull plain text out of a message.content value that may be a bare
    string or a list of content blocks (text/tool_use/tool_result/...).
    Skips non-text blocks (e.g. tool_result) entirely."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text")
                if isinstance(t, str) and t.strip():
                    return t
        return ""
    return ""


def _first_user_text(s) -> str:
    """Re-read the session's own transcript file and return the FIRST genuine
    human-authored user prompt text (skipping tool_result records, harness
    scaffolding like <command-name>/interrupt markers, and empty content).
    Memoized by path since transform() and analyze() each call this multiple
    times per backtest run. Never raises — a missing/unreadable/empty
    transcript just yields "" and the session is skipped from clustering."""
    path = getattr(s, "path", None)
    if not path:
        return ""
    if path in _FIRST_USER_TEXT_CACHE:
        return _FIRST_USER_TEXT_CACHE[path]

    text = ""
    try:
        p = Path(path)
        if p.is_file():
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if rec.get("type") != "user":
                        continue
                    if rec.get("toolUseResult") is not None:
                        continue  # this user record is a tool result, not a human prompt
                    if rec.get("isMeta"):
                        continue
                    msg = rec.get("message") or {}
                    content = msg.get("content")
                    candidate = _extract_text_from_content(content).strip()
                    if not candidate:
                        continue
                    low = candidate.lower()
                    if any(low.startswith(p) for p in _SKIP_PREFIXES):
                        continue
                    text = candidate
                    break
    except OSError:
        text = ""

    _FIRST_USER_TEXT_CACHE[path] = text
    return text


class RepeatedFlowsStrategy(Strategy):
    id = "repeated_flows"
    title = "Repeated-flow codification"
    tier = "estimated"
    priority = 30

    def __init__(self):
        self._clustered_session_ids: dict = {}

    def _cluster(self, sessions: list):
        # Group by project first (per spec), then similarity-cluster the
        # normalized "shape" signature within each project via difflib.
        by_project: dict = defaultdict(list)
        for s in sessions:
            by_project[s.project].append(s)

        clusters = []
        for proj, sess_list in by_project.items():
            # Re-read each session's real first user prompt; skip sessions
            # whose transcript can't be read or has no genuine human prompt
            # (e.g. pure tool-result-only sidechains) rather than crashing or
            # falling back to a content-free proxy.
            sigs = []
            for s in sess_list:
                raw_prompt = _first_user_text(s)
                if not raw_prompt:
                    continue
                sig = _normalize_prompt(raw_prompt)
                if not sig:
                    continue
                sigs.append((sig, raw_prompt, s))

            used = set()
            for i, (sig_a, raw_a, s_a) in enumerate(sigs):
                if i in used:
                    continue
                group = [s_a]
                used.add(i)
                for j in range(i + 1, len(sigs)):
                    if j in used:
                        continue
                    sig_b, raw_b, s_b = sigs[j]
                    ratio = difflib.SequenceMatcher(None, sig_a, sig_b).ratio()
                    if ratio >= 0.8:
                        group.append(s_b)
                        used.add(j)
                if len(group) >= MIN_CLUSTER_SIZE:
                    total_cost_g = sum(s.total_split_cost for s in group)
                    clusters.append(
                        {
                            "project": proj,
                            "sample_prompt_normalized": sig_a,
                            "sample_prompt_raw": raw_a[:200],
                            "count": len(group),
                            "total_cost_usd": round(total_cost_g, 4),
                            "avg_cost_usd": round(total_cost_g / len(group), 4),
                            "session_ids": [s.session_id for s in group],
                        }
                    )
        clusters.sort(key=lambda c: c["total_cost_usd"], reverse=True)
        return clusters

    def transform(self, sessions: list) -> list:
        out = deep_copy_sessions(sessions)
        clusters = self._cluster(sessions)
        clustered_ids = set()
        for c in clusters:
            for sid in c["session_ids"][1:]:  # keep the first occurrence at full cost; codify the repeats
                clustered_ids.add(sid)
        if not clustered_ids:
            return out
        for s in out:
            if s.session_id in clustered_ids:
                for t in s.turns:
                    t.input_tokens = int(t.input_tokens * (1 - RECOVER_FRACTION_ASSUMED))
                    t.output_tokens = int(t.output_tokens * (1 - RECOVER_FRACTION_ASSUMED))
                    t.cache_read = int(t.cache_read * (1 - RECOVER_FRACTION_ASSUMED))
                    t.cache_create_1h = int(t.cache_create_1h * (1 - RECOVER_FRACTION_ASSUMED))
                    t.cache_create_5m = int(t.cache_create_5m * (1 - RECOVER_FRACTION_ASSUMED))
        return out

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        clusters = self._cluster(sessions)
        top = clusters[:10]

        what = (
            "Codify recurring session flows (same shape of request, done repeatedly) into a script/slash-command. "
            f"ASSUMPTION STATED: clusters of >= {MIN_CLUSTER_SIZE} similar sessions in the same project "
            f"(normalized signature similarity >= 0.8) are 'repeated flows'; codifying a flow that ran K times "
            f"at avg cost C recovers {RECOVER_FRACTION_ASSUMED*100:.0f}% of the LLM cost on every run after the first "
            f"(the first run stays full-cost — it's what you'd study to build the script). "
            f"Found {len(clusters)} qualifying clusters."
        )
        why = (
            "Clusters are built from each session's REAL first human prompt (re-read directly from its "
            "transcript file at Session.path, skipping tool_result/system-injected/empty user records), "
            "normalized (lowercased, punctuation/digits/paths/UUIDs stripped, first ~20 tokens) and grouped "
            "within a project via difflib similarity >= 0.8 — not a project+transcript_kind+turn-count "
            "proxy, which would conflate unrelated sessions into one mega-cluster. Remaining assumptions: the "
            f"{RECOVER_FRACTION_ASSUMED*100:.0f}% recover fraction on repeats and the 0.8 similarity threshold "
            "are still judgment calls, not measured. Same request text recurring many times across sessions "
            "is the strongest signal that a human is manually re-running an LLM flow that a script could do "
            "near-instantly and near-free."
        )
        how = (
            "MANUAL steps: pick the top cluster below, read a few of its sessions to find the common flow, "
            "then write a script, a slash-command, or a hook that performs the mechanical repeated part; "
            "keep the LLM only for the genuinely variable/judgment part of the flow."
        )
        details = {
            "assumed_recover_fraction": RECOVER_FRACTION_ASSUMED,
            "min_cluster_size": MIN_CLUSTER_SIZE,
            "similarity_threshold": 0.8,
            "proxy_caveat": (
                "Real first-user-prompt clustering (re-read from transcript files), not a content-free proxy. "
                "Remaining assumptions: 0.7 recover fraction on repeats, 0.8 normalized-prompt similarity "
                "threshold within a project, and any session whose transcript can't be read or has no "
                "extractable human prompt is silently excluded rather than guessed at."
            ),
            "top_clusters": top,
        }

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="low",
            what=what,
            why=why,
            how=how,
            details=details,
        )


class KnowledgeContextStrategy(Strategy):
    id = "knowledge_context"
    title = "Second-brain / workflows (unquantifiable)"
    tier = "flagged"
    priority = 90

    def transform(self, sessions: list) -> list:
        return deep_copy_sessions(sessions)

    def analyze(self, sessions: list, ctx) -> StrategyResult:
        # Soft, qualitative signals we CAN see from transcripts, as evidence
        # only — never converted into a $ saving.
        n_compactions = sum(len(s.compaction_events) for s in sessions)
        long_sessions = sorted(sessions, key=lambda s: s.n_turns, reverse=True)[:5]
        long_sessions_out = [
            {"session_id": s.session_id, "project": s.project, "n_turns": s.n_turns, "cost_usd": round(s.total_split_cost, 4)}
            for s in long_sessions
        ]

        what = (
            "Organizing knowledge (a second brain / recall system), following proper workflows, and logging "
            "what's already been done reduces rework and re-derivation. This saving is REAL but CANNOT be "
            "measured from transcripts — it shows up as fewer future sessions and shorter ones, not as a "
            "token delta on the sessions we already have. No transform applied; standalone saving is $0 by design."
        )
        why = (
            "Without a memory/knowledge layer, every session re-derives context that a previous session already "
            "worked out — re-explaining the codebase, re-discovering the same bug, re-running the same "
            "diagnostic steps. Soft evidence in this window: "
            f"{n_compactions} compaction events (long sessions running out of context and re-summarizing), "
            f"and the longest sessions by turn count are listed in details — long, high-turn sessions are a "
            "weak proxy for 'this could have started from a saved answer instead of from scratch.'"
        )
        how = (
            "MANUAL practices: keep a project MEMORY.md/CONTEXT.md of decisions and gotchas so sessions don't "
            "re-derive them; use a recall/second-brain tool to save durable learnings at the end of a session; "
            "write down repeated workflows as checklists or skills instead of re-explaining them each time; "
            "log what's been tried and ruled out so future sessions don't repeat dead ends."
        )
        details = {
            "note": "qualitative signals only — not converted to $ savings",
            "n_compaction_events_in_window": n_compactions,
            "longest_sessions_by_turns": long_sessions_out,
        }

        return StrategyResult(
            id=self.id,
            title=self.title,
            tier=self.tier,
            confidence="low",
            what=what,
            why=why,
            how=how,
            details=details,
        )


def _get_strategies_estimated() -> list:
    return [
        PreambleTrimStrategy(),
        ModelRoutingStrategy(),
        RepeatedFlowsStrategy(),
        KnowledgeContextStrategy(),
    ]


# =============================================================================
# === report.py (self-contained interactive HTML report) =====================
# =============================================================================


def esc(s: Any) -> str:
    """HTML-escape any value (coerced to str first)."""
    if s is None:
        return ""
    return _html.escape(str(s), quote=True)


def fmt_usd(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "$0.00"
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.2f}"


def fmt_usd4(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "$0.0000"
    sign = "-" if v < 0 else ""
    return f"{sign}${abs(v):,.4f}"


def fmt_int(v: Any) -> str:
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return esc(v)


def fmt_pct(numer: float, denom: float) -> str:
    if not denom:
        return "0%"
    return f"{(numer / denom * 100.0):.1f}%"


TIER_META = {
    "proven": {"label": "PROVEN", "class": "badge-proven"},
    "estimated": {"label": "ESTIMATE", "class": "badge-estimated"},
    "flagged": {"label": "NOT MEASURABLE", "class": "badge-flagged"},
}

CONF_META = {
    "high": "conf-high",
    "medium": "conf-medium",
    "low": "conf-low",
}

TIER_ORDER = {"proven": 0, "estimated": 1, "flagged": 2}

TIER_TIP = {
    "proven": "Proven = re-priced from your actual token counts. Never a projection.",
    "estimated": "Estimated = a directional projection from a stated assumption. Never counted in your headline score.",
    "flagged": "Flagged = a real lever we can't currently quantify from transcript data alone.",
}

SCORE_TIP = (
    "How efficiently you're spending, 0-100, normalized to your total spend so it's comparable "
    "across users. Higher is better; it counts only changes we proved against your real token counts."
)
BASELINE_TIP = "What you actually spent in this window, before any changes — the number every saving is measured against."
PROVEN_SAVED_TIP = (
    "Proven = re-priced from your actual token counts. This is the real, headline saving — "
    "no assumptions about behavior you haven't shown."
)
ESTIMATED_ADDITIONAL_TIP = (
    "Estimated = a directional projection from an assumption about your current setup; "
    "never counted in your headline score."
)
MARGINAL_TIP = (
    "What this change saves ON TOP of the changes ranked above it — so the column sums to "
    "the true total with no double-counting."
)
ALONE_TIP = (
    "What this change would save on its own, ignoring the others. Bigger than marginal when changes overlap."
)


def info_icon(tip: str) -> str:
    """A tiny, keyboard-accessible (i) info affordance with a CSS/JS tooltip.
    No external libraries, no network — pure inline markup."""
    return f"<span class='info' tabindex='0' data-tip='{esc(tip)}'>&#9432;</span>"


def _is_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


def render_details_value(key: str, value: Any, depth: int = 0) -> str:
    """Render an arbitrary details{} value as small nested HTML. Handles:
    - list[dict] -> a small table (union of keys as columns)
    - list[scalar] -> a bullet list
    - dict -> nested key/value block
    - scalar -> plain text
    """
    if depth > 4:
        return f"<div class='kv-scalar'>{esc(value)}</div>"

    if _is_scalar(value):
        if isinstance(value, float):
            disp = f"{value:,.4f}" if abs(value) < 1000 else f"{value:,.2f}"
        else:
            disp = value
        return f"<span class='kv-scalar'>{esc(disp)}</span>"

    if isinstance(value, list):
        if not value:
            return "<span class='kv-empty'>(none)</span>"
        if all(isinstance(x, dict) for x in value):
            cols = []
            for row in value:
                for k in row.keys():
                    if k not in cols:
                        cols.append(k)
            parts = ["<div class='table-scroll'><table class='mini-table'><thead><tr>"]
            for c in cols:
                parts.append(f"<th>{esc(c)}</th>")
            parts.append("</tr></thead><tbody>")
            for row in value:
                parts.append("<tr>")
                for c in cols:
                    v = row.get(c, "")
                    if isinstance(v, float):
                        v = f"{v:,.4f}" if abs(v) < 1000 else f"{v:,.2f}"
                    parts.append(f"<td>{esc(v)}</td>")
                parts.append("</tr>")
            parts.append("</tbody></table></div>")
            return "".join(parts)
        # list of scalars/other
        items = "".join(f"<li>{render_details_value(key, x, depth + 1)}</li>" for x in value)
        return f"<ul class='kv-list'>{items}</ul>"

    if isinstance(value, dict):
        if not value:
            return "<span class='kv-empty'>(none)</span>"
        rows = []
        for k, v in value.items():
            rows.append(
                f"<div class='kv-row'><span class='kv-key'>{esc(k)}</span>"
                f"<span class='kv-val'>{render_details_value(k, v, depth + 1)}</span></div>"
            )
        return f"<div class='kv-block'>{''.join(rows)}</div>"

    return f"<span class='kv-scalar'>{esc(value)}</span>"


def render_details(details: dict) -> str:
    if not details:
        return "<div class='kv-empty'>No further detail recorded for this strategy.</div>"
    parts = []
    for k, v in details.items():
        parts.append(
            "<div class='detail-field'>"
            f"<div class='detail-field-key'>{esc(k)}</div>"
            f"<div class='detail-field-val'>{render_details_value(k, v)}</div>"
            "</div>"
        )
    return "".join(parts)


def _concentration_note(details: dict) -> str:
    """Best-effort scan of a details{} dict for concentration/data-starvation
    signals so we can render a visible warning without every strategy having
    to opt in explicitly. Looks for common shapes: a single dominant entry in
    a 'worst_offenders'/'top_offenders' list, or n_sessions_* == 0/1."""
    notes = []
    for key in ("worst_offenders", "top_offenders"):
        lst = details.get(key)
        if isinstance(lst, list) and len(lst) >= 1:
            total = 0.0
            vals = []
            for row in lst:
                if not isinstance(row, dict):
                    continue
                for vk in ("est_recoverable_usd", "wasted_tokens", "tokens_wasted", "saving_usd"):
                    if vk in row:
                        try:
                            vals.append(float(row[vk]))
                        except (TypeError, ValueError):
                            pass
                        break
            if vals:
                total = sum(vals)
                top = max(vals)
                if total > 0 and (top / total) > 0.85 and len(vals) >= 1:
                    n_turns = None
                    for row in lst:
                        if isinstance(row, dict) and "n_turns" in row:
                            n_turns = row["n_turns"]
                            break
                    extra = f" ({fmt_int(n_turns)}-turn session)" if n_turns else ""
                    notes.append(
                        f"concentrated in ~1 of {len(vals)} listed sessions{extra} — "
                        f"{top/total*100:.0f}% of this row's estimate — may not generalize to a typical session"
                    )
    for nk in ("n_sessions_affected", "n_sessions_over", "n_sessions_over_threshold", "n_gaps_recovered"):
        if nk in details:
            try:
                n = int(details[nk])
                if n <= 1:
                    notes.append(f"data-starved: only {n} qualifying session(s)/event(s) in this window")
            except (TypeError, ValueError):
                pass
    return " · ".join(notes)


def render_score_svg(score: float, grade: str) -> str:
    score = max(0.0, min(100.0, score))
    r = 80
    cx = cy = 100
    circumference = 2 * 3.14159265 * r
    offset = circumference * (1 - score / 100.0)
    if score >= 90:
        color = "var(--score-a)"
    elif score >= 80:
        color = "var(--score-b)"
    elif score >= 70:
        color = "var(--score-c)"
    elif score >= 60:
        color = "var(--score-d)"
    else:
        color = "var(--score-f)"
    return f"""
<svg viewBox="0 0 200 200" class="score-dial" role="img" aria-label="Efficiency score {score:.0f} out of 100, grade {esc(grade)}">
  <circle cx="{cx}" cy="{cy}" r="{r}" class="score-track" fill="none" stroke-width="16"></circle>
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke-width="16" stroke="{color}"
    stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"
    transform="rotate(-90 {cx} {cy})" class="score-arc"></circle>
  <text x="100" y="92" text-anchor="middle" class="score-number" fill="{color}">{score:.0f}</text>
  <text x="100" y="122" text-anchor="middle" class="score-grade">grade {esc(grade)}</text>
</svg>
"""


def render_bar_rows(items: list[tuple[str, float]], max_rows: int = 8) -> str:
    items = sorted(items, key=lambda kv: -kv[1])[:max_rows]
    if not items:
        return "<div class='kv-empty'>No data.</div>"
    top = max(v for _, v in items) or 1.0
    parts = ["<div class='bar-chart'>"]
    for label, val in items:
        pct = max(0.5, val / top * 100.0)
        parts.append(
            "<div class='bar-row'>"
            f"<div class='bar-label' title='{esc(label)}'>{esc(label)}</div>"
            f"<div class='bar-track'><div class='bar-fill' style='width:{pct:.2f}%'></div></div>"
            f"<div class='bar-value'>{fmt_usd(val)}</div>"
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def render(stack_result: dict, price_summary: dict, ctx: Any, window: str, meta: dict) -> str:
    baseline = stack_result["baseline_usd"]
    optimized_proven = stack_result["optimized_usd_proven"]
    optimized_all = stack_result["optimized_usd_all"]
    proven_saved = stack_result["proven_saved_usd"]
    estimated_additional = stack_result["estimated_additional_usd"]
    score = stack_result["score"]
    grade = stack_result["grade"]
    results = stack_result["results"]

    pct_saved = fmt_pct(proven_saved, baseline) if baseline else "0%"

    n_sessions = price_summary.get("n_sessions", 0)
    n_turns = price_summary.get("n_turns", 0)
    date_range = price_summary.get("date_range", (None, None))
    generated_at = meta.get("generated_at", "")

    # ---- sort results for display: tier order, then largest marginal first
    sorted_results = sorted(
        results,
        key=lambda r: (TIER_ORDER.get(r.tier, 99), -r.marginal_saving_usd),
    )

    rows_html = []
    for i, res in enumerate(sorted_results):
        tier_meta = TIER_META.get(res.tier, {"label": res.tier.upper(), "class": "badge-flagged"})
        conf_class = CONF_META.get(res.confidence, "conf-medium")
        row_id = f"strat-{i}"
        conc_note = _concentration_note(res.details or {})

        alone_val = None
        if isinstance(res.details, dict):
            alone_val = res.details.get("standalone_saving_usd_override")
        if alone_val is None:
            alone_val = res.standalone_saving_usd

        marginal_display = fmt_usd(res.marginal_saving_usd) if res.tier != "flagged" else "—"
        alone_display = fmt_usd(alone_val) if res.tier != "flagged" else "—"

        warn_html = (
            f"<div class='row-warning'>&#9888; {esc(conc_note)}</div>" if conc_note else ""
        )

        title_tip = " ".join(t for t in (res.what, res.why) if t)[:280] or res.title
        tier_tip = TIER_TIP.get(res.tier, "")

        rows_html.append(f"""
<tr class="strat-row tier-{esc(res.tier)}" data-target="{row_id}">
  <td class="col-expand"><span class="chevron">&#9656;</span></td>
  <td class="col-title">
    <div class="strat-title">{esc(res.title)} {info_icon(title_tip)}</div>
    <div class="strat-id">{esc(res.id)}</div>
    {warn_html}
  </td>
  <td class="col-badge">
    <span class="badge {tier_meta['class']}">{tier_meta['label']}</span>{info_icon(tier_tip)}
    {"<span class='badge conf-badge " + conf_class + "'>" + esc(res.confidence) + "</span>" if res.tier != "flagged" else ""}
  </td>
  <td class="col-money">{marginal_display}</td>
  <td class="col-money col-alone">{alone_display}</td>
</tr>
<tr class="strat-detail-row" id="{row_id}" hidden>
  <td colspan="5">
    <div class="strat-detail">
      <div class="detail-grid">
        <div class="detail-block">
          <h4>What</h4>
          <p>{esc(res.what) or '<span class="kv-empty">(not provided)</span>'}</p>
        </div>
        <div class="detail-block">
          <h4>Why it costs</h4>
          <p>{esc(res.why) or '<span class="kv-empty">(not provided)</span>'}</p>
        </div>
        <div class="detail-block">
          <h4>How to apply (manual)</h4>
          <p>{esc(res.how) or '<span class="kv-empty">(not provided)</span>'}</p>
        </div>
      </div>
      <div class="detail-block detail-drilldown">
        <h4>Details</h4>
        {render_details(res.details or {})}
      </div>
    </div>
  </td>
</tr>
""")

    # marginal-consistency footnote check (should sum to baseline - optimized_all)
    marginal_sum = sum(r.marginal_saving_usd for r in results)

    # ---- spend breakdown ----
    per_model = price_summary.get("per_model", {})
    model_bar_items = [(m, v.get("split_cost", 0.0)) for m, v in per_model.items()]
    model_bars = render_bar_rows(model_bar_items)

    per_project = price_summary.get("per_project", {})
    project_bar_items = [(p, v.get("split_cost", 0.0)) for p, v in per_project.items()]
    project_bars = render_bar_rows(project_bar_items, max_rows=10)

    component_items = [
        ("input", price_summary.get("input_cost", 0.0)),
        ("output (5x mult)", price_summary.get("output_cost", 0.0)),
        ("cache_read (0.1x mult)", price_summary.get("cache_read_cost", 0.0)),
        ("cache_write (1.25-2x mult)", price_summary.get("cache_write_cost", 0.0)),
    ]
    component_bars = render_bar_rows(component_items, max_rows=4)

    # ---- honesty callouts ----
    callouts = []
    for res in results:
        note = _concentration_note(res.details or {})
        if note:
            callouts.append(f"<li><strong>{esc(res.title)}</strong>: {esc(note)}</li>")
    est_module_ok = meta.get("estimated_module_ok", True)
    if not est_module_ok:
        callouts.append(
            "<li><strong>Estimated-tier strategies unavailable this run</strong>: "
            f"{esc(meta.get('estimated_module_error') or 'estimated strategies failed to load')} "
            "— proven-tier numbers above are unaffected, but the ESTIMATE bracket may be incomplete.</li>"
        )
    callouts_html = "".join(callouts) if callouts else "<li>No concentration or data-starvation flags were raised for this window.</li>"

    window_esc = esc(window)
    meta_line = (
        f"window <strong>{window_esc}</strong> &middot; "
        f"{fmt_int(n_sessions)} sessions &middot; {fmt_int(n_turns)} turns &middot; "
        f"{esc(date_range[0] or '—')} &rarr; {esc(date_range[1] or '—')} &middot; "
        f"generated {esc(generated_at)}"
    )

    score_svg = render_score_svg(score, grade)

    title = "Claude Code Spend Report"

    css = _CSS
    js = _JS

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{css}</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div class="hero-top">
      <div class="hero-score">{score_svg}
        <div class="score-caption">Efficiency Score {info_icon(SCORE_TIP)} — comparable across users regardless of spend.<br>
          High = already efficient. Low = lots recoverable.</div>
      </div>
      <div class="hero-copy">
        <div class="hero-line">
          In the last <strong>{window_esc}</strong> you spent <strong>{fmt_usd(baseline)}</strong>{info_icon(BASELINE_TIP)}.
          Optimized (<span class="tag-proven">proven</span>): <strong>{fmt_usd(optimized_proven)}</strong>
          &rarr; you could save <strong class="save-amount">{fmt_usd(proven_saved)}</strong> ({pct_saved}) {info_icon(PROVEN_SAVED_TIP)}.
        </div>
        <div class="hero-line hero-line-estimated">
          With estimated changes too, potentially as low as <strong>{fmt_usd(optimized_all)}</strong>
          <span class="hero-estimated-tag">(bracket only — not the headline; see ESTIMATE rows below)</span> {info_icon(ESTIMATED_ADDITIONAL_TIP)}.
        </div>
        <div class="hero-meta">{meta_line}</div>
      </div>
    </div>
  </header>

  <details class="basics-strip">
    <summary>How to read this report</summary>
    <ul>
      <li><strong>Score</strong> is 0-100, normalized to your spend, and only counts <strong>proven</strong> changes.</li>
      <li><strong>Proven</strong> re-prices your real recorded tokens as if a change were already applied. <strong>Estimated</strong> projects a stated assumption onto your real usage — directionally useful, not guaranteed.</li>
      <li><strong>Marginal $</strong> is the change's saving on top of everything ranked above it — the column sums to the true total with no double-counting.</li>
      <li><strong>$ if applied alone</strong> is the same change compared against your real baseline in isolation; it does not stack with the others.</li>
      <li>Nothing here is applied automatically — every recommendation is something <strong>you</strong> apply manually.</li>
      <li>Hover or focus any &#9432; icon for a short plain-language definition of that term.</li>
    </ul>
  </details>

  <main>
    <section class="card">
      <h2>Recommendations</h2>
      <p class="section-note">
        Ranked PROVEN &rarr; ESTIMATED &rarr; NOT MEASURABLE. <strong>Marginal $</strong> is the honest
        stacked number: savings on top of every strategy listed above it. Marginal values sum exactly to
        the total achievable savings — they never double-count. <strong>$ if applied alone</strong> is a
        separate, standalone comparison against your real baseline; it does not stack with the others.
        Click any row to expand what/why/how and full details.
      </p>
      <div class="table-scroll">
        <table class="reco-table">
          <thead>
            <tr>
              <th class="col-expand"></th>
              <th class="col-title">Strategy</th>
              <th class="col-badge">Tier</th>
              <th class="col-money">Marginal $ saved {info_icon(MARGINAL_TIP)}</th>
              <th class="col-money">$ if applied alone {info_icon(ALONE_TIP)}</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
      <p class="table-footnote">
        sum(marginal $) = {fmt_usd4(marginal_sum)} &middot;
        baseline &minus; optimized(all) = {fmt_usd4(baseline - optimized_all)}
      </p>
    </section>

    <section class="card">
      <h2>Spend breakdown</h2>
      <div class="breakdown-grid">
        <div>
          <h3>Per model</h3>
          {model_bars}
        </div>
        <div>
          <h3>Cost components</h3>
          {component_bars}
        </div>
        <div>
          <h3>Top projects by spend</h3>
          {project_bars}
        </div>
      </div>
    </section>

    <section class="card">
      <h2>Honesty callouts</h2>
      <ul class="callout-list">
        {callouts_html}
      </ul>
      <p class="section-note">
        <strong>Proven</strong> strategies re-price your real recorded tokens as if the change had
        already been applied — no assumptions about behavior you haven't shown. <strong>Estimated</strong>
        strategies model a stated assumption (e.g. how much of a prompt is reusable boilerplate) applied
        to your real usage — directionally useful, not a guarantee. <strong>Not measurable</strong>
        strategies are real levers we can't currently quantify from transcript data alone.
      </p>
    </section>
  </main>

  <footer class="page-footer">
    Claude Code spend backtester &middot; window {window_esc} &middot; generated {esc(generated_at)}
  </footer>
</div>

<script>{js}</script>
</body>
</html>
"""
    return html_doc


_CSS = """
:root {
  --bg: #f7f7f8;
  --card-bg: #ffffff;
  --text: #1a1a1f;
  --text-dim: #5b5b66;
  --border: #e2e2e8;
  --accent: #6a4cff;
  --score-a: #1f9d55;
  --score-b: #5aa716;
  --score-c: #d69e00;
  --score-d: #e07b1a;
  --score-f: #d1403f;
  --badge-proven-bg: #1f9d55;
  --badge-proven-fg: #ffffff;
  --badge-estimated-bg: #e9e2ff;
  --badge-estimated-fg: #5432c9;
  --badge-flagged-bg: #ececef;
  --badge-flagged-fg: #6c6c78;
  --warn-bg: #fff4e5;
  --warn-fg: #92450a;
  --bar-track: #eceef2;
  --bar-fill: #6a4cff;
  --save-color: #1f9d55;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #16161b;
    --card-bg: #1e1e25;
    --text: #ecebf1;
    --text-dim: #a3a3ae;
    --border: #313139;
    --accent: #9c85ff;
    --badge-estimated-bg: #322a52;
    --badge-estimated-fg: #c8b8ff;
    --badge-flagged-bg: #2a2a32;
    --badge-flagged-fg: #a3a3ae;
    --warn-bg: #3a2a12;
    --warn-fg: #ffb877;
    --bar-track: #2a2a33;
    --bar-fill: #9c85ff;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #16161b;
  --card-bg: #1e1e25;
  --text: #ecebf1;
  --text-dim: #a3a3ae;
  --border: #313139;
  --accent: #9c85ff;
  --badge-estimated-bg: #322a52;
  --badge-estimated-fg: #c8b8ff;
  --badge-flagged-bg: #2a2a32;
  --badge-flagged-fg: #a3a3ae;
  --warn-bg: #3a2a12;
  --warn-fg: #ffb877;
  --bar-track: #2a2a33;
  --bar-fill: #9c85ff;
  color-scheme: dark;
}

* { box-sizing: border-box; }
body { background: var(--bg); color: var(--text); }

.page { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }

.hero {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px;
  margin-bottom: 24px;
}
.hero-top { display: flex; gap: 28px; align-items: center; flex-wrap: wrap; }
.hero-score { flex: 0 0 auto; text-align: center; max-width: 220px; }
.score-dial { width: 180px; height: 180px; }
.score-track { stroke: var(--bar-track); }
.score-number { font-size: 46px; font-weight: 700; font-variant-numeric: tabular-nums; }
.score-grade { font-size: 13px; fill: var(--text-dim); text-transform: uppercase; letter-spacing: 0.05em; }
.score-caption { font-size: 12px; color: var(--text-dim); margin-top: 4px; line-height: 1.4; }

.hero-copy { flex: 1 1 320px; min-width: 280px; }
.hero-line { font-size: 17px; line-height: 1.5; margin-bottom: 10px; }
.hero-line strong { font-variant-numeric: tabular-nums; }
.save-amount { color: var(--save-color); }
.tag-proven { color: var(--badge-proven-bg); font-weight: 600; }
.hero-line-estimated {
  font-size: 14px;
  color: var(--text-dim);
  border-top: 1px dashed var(--border);
  padding-top: 10px;
  opacity: 0.85;
}
.hero-estimated-tag { font-size: 11px; opacity: 0.8; }
.hero-meta { font-size: 12px; color: var(--text-dim); margin-top: 8px; }

main { display: flex; flex-direction: column; gap: 24px; }

.card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 20px 22px;
}
.card h2 { margin: 0 0 8px; font-size: 18px; }
.section-note { font-size: 13px; color: var(--text-dim); line-height: 1.5; margin: 0 0 14px; }

.table-scroll { overflow-x: auto; }

.reco-table { border-collapse: collapse; width: 100%; font-size: 14px; min-width: 640px; }
.reco-table thead th {
  text-align: left; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--text-dim); border-bottom: 1px solid var(--border); padding: 8px 10px;
}
.strat-row { cursor: pointer; border-bottom: 1px solid var(--border); }
.strat-row:hover { background: color-mix(in srgb, var(--accent) 6%, transparent); }
.strat-row td { padding: 10px; vertical-align: top; }
.col-expand { width: 24px; }
.chevron { display: inline-block; transition: transform 0.15s ease; color: var(--text-dim); }
.strat-row.open .chevron { transform: rotate(90deg); }
.strat-title { font-weight: 600; }
.strat-id { font-size: 11px; color: var(--text-dim); font-family: ui-monospace, monospace; }
.col-money { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.col-alone { color: var(--text-dim); }
.row-warning {
  margin-top: 4px; font-size: 11.5px; background: var(--warn-bg); color: var(--warn-fg);
  padding: 3px 6px; border-radius: 6px; display: inline-block;
}

.strat-detail-row td { padding: 0; border-bottom: 1px solid var(--border); }
.strat-detail { padding: 14px 16px 18px 34px; background: color-mix(in srgb, var(--accent) 4%, transparent); }
.detail-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 12px; }
.detail-block h4 { margin: 0 0 4px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; color: var(--text-dim); }
.detail-block p { margin: 0; font-size: 13.5px; line-height: 1.55; }
.detail-drilldown { margin-top: 6px; }

.badge {
  display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.03em;
  padding: 3px 8px; border-radius: 999px; text-transform: uppercase; margin-right: 4px;
}
.badge-proven { background: var(--badge-proven-bg); color: var(--badge-proven-fg); }
.badge-estimated { background: var(--badge-estimated-bg); color: var(--badge-estimated-fg); opacity: 0.9; }
.badge-flagged { background: var(--badge-flagged-bg); color: var(--badge-flagged-fg); }
.conf-badge { background: transparent; border: 1px solid var(--border); color: var(--text-dim); font-weight: 600; }

.table-footnote { font-size: 11.5px; color: var(--text-dim); margin: 10px 0 0; font-variant-numeric: tabular-nums; }

.breakdown-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 20px; }
.breakdown-grid h3 { font-size: 13px; margin: 0 0 8px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.03em; }

.bar-chart { display: flex; flex-direction: column; gap: 6px; }
.bar-row { display: grid; grid-template-columns: 110px 1fr 80px; align-items: center; gap: 8px; font-size: 12.5px; }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-dim); }
.bar-track { background: var(--bar-track); border-radius: 4px; height: 10px; overflow: hidden; }
.bar-fill { background: var(--bar-fill); height: 100%; border-radius: 4px; }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; }

.callout-list { margin: 0; padding-left: 18px; font-size: 13.5px; line-height: 1.6; }
.callout-list li { margin-bottom: 6px; }

.kv-block { display: flex; flex-direction: column; gap: 2px; }
.kv-row { display: flex; gap: 6px; font-size: 12.5px; }
.kv-key { color: var(--text-dim); min-width: 140px; }
.kv-val { flex: 1; word-break: break-word; }
.kv-empty { color: var(--text-dim); font-style: italic; }
.kv-list { margin: 2px 0; padding-left: 16px; font-size: 12.5px; }

.mini-table { border-collapse: collapse; font-size: 12px; width: 100%; }
.mini-table th, .mini-table td { border-bottom: 1px solid var(--border); padding: 4px 8px; text-align: left; white-space: nowrap; }
.mini-table th { color: var(--text-dim); font-weight: 600; }

.detail-field { margin-bottom: 10px; }
.detail-field-key { font-size: 11px; text-transform: uppercase; color: var(--text-dim); letter-spacing: 0.03em; margin-bottom: 2px; }

.page-footer { text-align: center; font-size: 11.5px; color: var(--text-dim); margin-top: 28px; }

@media (max-width: 640px) {
  .hero-top { flex-direction: column; align-items: flex-start; }
  .bar-row { grid-template-columns: 80px 1fr 64px; }
}

.basics-strip {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 10px 16px;
  margin-bottom: 24px;
  font-size: 13px;
  color: var(--text-dim);
}
.basics-strip summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--text);
  list-style: none;
  outline: none;
}
.basics-strip summary::-webkit-details-marker { display: none; }
.basics-strip summary::before { content: "▸ "; color: var(--text-dim); }
.basics-strip[open] summary::before { content: "▾ "; }
.basics-strip ul { margin: 10px 0 2px; padding-left: 18px; line-height: 1.6; }
.basics-strip li { margin-bottom: 4px; }

.info {
  position: relative;
  display: inline-block;
  color: var(--text-dim);
  font-size: 12px;
  cursor: help;
  vertical-align: 0.05em;
  border-radius: 50%;
  outline: none;
}
.info:hover, .info:focus { color: var(--accent); }
.info::after {
  content: attr(data-tip);
  position: absolute;
  left: 50%;
  bottom: 135%;
  transform: translateX(-50%);
  background: var(--text);
  color: var(--bg);
  font-size: 11.5px;
  font-weight: 400;
  line-height: 1.4;
  padding: 7px 9px;
  border-radius: 8px;
  width: max-content;
  max-width: 260px;
  white-space: normal;
  text-transform: none;
  letter-spacing: normal;
  box-shadow: 0 4px 14px rgba(0,0,0,0.2);
  opacity: 0;
  visibility: hidden;
  transition: opacity 0.1s ease;
  z-index: 20;
  pointer-events: none;
}
.info:hover::after, .info:focus::after {
  opacity: 1;
  visibility: visible;
}
.col-title .info::after, .strat-title .info::after { left: 0; transform: none; }
"""

_JS = """
document.addEventListener('click', function (e) {
  var row = e.target.closest('.strat-row');
  if (!row) return;
  var id = row.getAttribute('data-target');
  var detail = document.getElementById(id);
  if (!detail) return;
  var willOpen = detail.hidden;
  detail.hidden = !willOpen;
  row.classList.toggle('open', willOpen);
});

document.addEventListener('keydown', function (e) {
  if (e.key === 'Escape' && document.activeElement && document.activeElement.classList &&
      document.activeElement.classList.contains('info')) {
    document.activeElement.blur();
  }
});
"""


# =============================================================================
# === backtest.py (CLI entrypoint) ============================================
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Claude Code spend backtester: score, recommendations, HTML report.")
    p.add_argument(
        "--window",
        type=str,
        default="30d",
        help="'full', 'Nd' (e.g. 7d, 30d), or an ISO date 'YYYY-MM-DD' (since that date). Default: 30d",
    )
    p.add_argument(
        "--projects-dir",
        type=str,
        default=None,
        help="Root directory containing per-project session folders (default: ~/.claude/projects)",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output HTML path (default: ./report.html)",
    )
    p.add_argument(
        "--no-open",
        action="store_true",
        help="Do not try to open the report in a browser after writing it.",
    )
    p.add_argument(
        "--cache",
        action="store_true",
        help="Use/write the .cache/sessions_<window>.json cache instead of always re-parsing.",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color in the terminal summary (also honors NO_COLOR env var).",
    )
    return p


def _cache_slug(window: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", window)


def resolve_out_path(arg) -> Path:
    """Resolve the --out argument to an absolute path.

    When --out is not given, default to report.html in the CURRENT WORKING
    DIRECTORY (not relative to this script file) — this matters when the
    script is run via process substitution (e.g. `python3 <(curl ...)`),
    where __file__ resolves to something like /dev/fd/11 and a report.html
    next to it is unwritable.
    """
    if arg:
        return Path(arg).expanduser().resolve()
    return Path.cwd() / "report.html"


def _get_strategies() -> tuple[list, bool, Optional[str]]:
    """Gather strategies from every strategy family. The estimated-tier
    strategies (skill/CLAUDE.md scanning, model routing, repeated-flow
    clustering) are wrapped defensively so a scan failure never takes down
    the proven-tier pipeline."""
    strategies = list(_get_strategies_cache()) + list(_get_strategies_behavior())
    estimated_ok = True
    estimated_err = None
    try:
        strategies += list(_get_strategies_estimated())
    except Exception as e:  # pragma: no cover - defensive
        estimated_ok = False
        estimated_err = f"{type(e).__name__}: {e}"
        print(f"WARNING: estimated-tier strategies failed, continuing without them: {estimated_err}")
        traceback.print_exc()
    return strategies, estimated_ok, estimated_err


def _use_color(no_color: bool) -> bool:
    import os
    if no_color:
        return False
    if os.environ.get("NO_COLOR") is not None:
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


class _Ansi:
    """ANSI helper that no-ops every attribute when color is disabled."""

    def __init__(self, enabled: bool):
        codes = {
            "reset": "\033[0m",
            "bold": "\033[1m",
            "dim": "\033[2m",
            "green": "\033[32m",
            "grey": "\033[90m",
            "yellow": "\033[33m",
        }
        if enabled:
            for k, v in codes.items():
                setattr(self, k, v)
        else:
            for k in codes:
                setattr(self, k, "")

    def wrap(self, s: str, *codes: str) -> str:
        if not any(codes):
            return s
        return "".join(codes) + s + self.reset


_TIER_WORD = {"proven": "PROVEN", "estimated": "ESTIMATE", "flagged": "FLAGGED"}


def _truncate(s: str, width: int) -> str:
    s = s or ""
    if len(s) <= width:
        return s
    if width <= 1:
        return s[:width]
    return s[: width - 1] + "…"


def _table_border(widths: list, left: str, mid: str, right: str, fill: str = "─") -> str:
    segs = [fill * (w + 2) for w in widths]
    return left + mid.join(segs) + right


def print_summary(stack_result: dict, price_summary: dict, window: str, no_color: bool = False) -> None:
    color = _use_color(no_color)
    a = _Ansi(color)

    score = stack_result["score"]
    grade = stack_result["grade"]
    baseline = stack_result["baseline_usd"]
    optimized_proven = stack_result["optimized_usd_proven"]
    proven_saved = stack_result["proven_saved_usd"]
    optimized_all = stack_result["optimized_usd_all"]
    estimated_additional = stack_result["estimated_additional_usd"]
    pct_saved = (proven_saved / baseline * 100.0) if baseline else 0.0

    n_sessions = price_summary.get("n_sessions", 0)
    n_turns = price_summary.get("n_turns", 0)
    date_range = price_summary.get("date_range", (None, None))

    # ------------------------------------------------------------- SUMMARY
    print()
    print(a.wrap(f"  {grade}  ", a.bold) + a.wrap(f"Score {score:.0f}/100", a.bold) +
          f"   ({window}, {n_sessions:,} sessions, {n_turns:,} turns, "
          f"{date_range[0] or '—'} .. {date_range[1] or '—'})")
    print()
    print(f"  Baseline spend:        {a.wrap(f'${baseline:,.2f}', a.bold)}")
    print(
        f"  Proven-optimized:      {a.wrap(f'${optimized_proven:,.2f}', a.bold)}   "
        + a.wrap(f"(saved ${proven_saved:,.2f}, {pct_saved:.1f}% of baseline)", a.green, a.bold)
    )
    print(
        a.wrap(
            f"  + estimated, could also save an additional ${estimated_additional:,.2f} "
            f"(-> as low as ${optimized_all:,.2f}, not counted in the score)",
            a.dim, a.grey,
        )
    )
    print()

    # -------------------------------------------------------------- TABLE
    results = stack_result["results"]
    order = {"proven": 0, "estimated": 1, "flagged": 2}
    sorted_results = sorted(results, key=lambda r: (order.get(r.tier, 99), -r.marginal_saving_usd))

    widths = [22, 8, 4, 10, 10]
    headers = ["Strategy", "Tier", "Conf", "Marginal $", "$ if alone"]

    print(_table_border(widths, "┌", "┬", "┐"))
    header_cells = [f" {h:<{w}} " for h, w in zip(headers, widths)]
    print("│" + "│".join(header_cells) + "│")
    print(_table_border(widths, "├", "┼", "┤"))

    for res in sorted_results:
        skipped = bool((res.details or {}).get("skipped_in_stack"))
        title = _truncate(res.title, widths[0])
        tier_word = _TIER_WORD.get(res.tier, res.tier.upper())
        conf = _truncate((res.confidence or "")[:4], widths[2])

        if res.tier == "flagged":
            marginal_str = "—"
            alone_str = "—"
        elif skipped:
            marginal_str = "$0 (no add'l)"
            alone_str = f"${res.standalone_saving_usd:,.2f}"
        else:
            marginal_str = f"${res.marginal_saving_usd:,.2f}"
            alone_str = f"${res.standalone_saving_usd:,.2f}"

        marginal_str = _truncate(marginal_str, widths[3])
        alone_str = _truncate(alone_str, widths[4])

        if res.tier == "proven":
            tier_disp = a.wrap(f"{tier_word:<{widths[1]}}", a.green, a.bold)
            marginal_disp = a.wrap(f"{marginal_str:>{widths[3]}}", a.green)
        elif res.tier == "estimated":
            tier_disp = a.wrap(f"{tier_word:<{widths[1]}}", a.dim, a.grey)
            marginal_disp = a.wrap(f"{marginal_str:>{widths[3]}}", a.dim, a.grey)
        else:
            tier_disp = a.wrap(f"{tier_word:<{widths[1]}}", a.dim, a.grey)
            marginal_disp = f"{marginal_str:>{widths[3]}}"

        row = (
            f" {title:<{widths[0]}} │ {tier_disp} │ {conf:<{widths[2]}} │ "
            f"{marginal_disp} │ {alone_str:>{widths[4]}} "
        )
        print("│" + row + "│")

    print(_table_border(widths, "└", "┴", "┘"))
    print()
    print("  Rows marked — are not measurable from transcript data; \"no add'l\" strategies")
    print("  only help standalone, not once other strategies above them are already applied.")


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    projects_dir = Path(args.projects_dir).expanduser() if args.projects_dir else None

    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_path = cache_dir / f"sessions_{_cache_slug(args.window)}.json"

    sessions = None
    if args.cache and cache_path.is_file():
        try:
            sessions = sessions_from_json(cache_path.read_text(encoding="utf-8"))
            print(f"Loaded {len(sessions)} sessions from cache: {cache_path}")
        except Exception as e:
            print(f"WARNING: failed to load cache {cache_path} ({e}); re-parsing.")
            sessions = None

    if sessions is None:
        print(f"Parsing sessions for window={args.window!r} ...")
        sessions = load_sessions(projects_dir=projects_dir, window=args.window)
        print(f"Parsed {len(sessions)} sessions.")
        if args.cache:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(sessions_to_json(sessions), encoding="utf-8")
            print(f"Wrote session cache: {cache_path}")

    ctx = build_context(args.window, projects_dir)

    strategies, estimated_ok, estimated_err = _get_strategies()
    print(f"Loaded {len(strategies)} strategies.")

    stack_result = run_stack(sessions, strategies, ctx)
    price_summary = price_sessions(sessions)

    print_summary(stack_result, price_summary, args.window, no_color=args.no_color)

    meta = {
        "window": args.window,
        "projects_dir": str(ctx.projects_dir),
        "generated_at": ctx.now.isoformat(),
        "estimated_module_ok": estimated_ok,
        "estimated_module_error": estimated_err,
    }

    html_doc = render(stack_result, price_summary, ctx, args.window, meta)

    out_path = resolve_out_path(args.out)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html_doc, encoding="utf-8")
    except OSError as e:
        fallback_path = Path.cwd() / "report.html"
        print(f"WARNING: could not write report to {out_path} ({e}); falling back to {fallback_path}")
        out_path = fallback_path
        out_path.write_text(html_doc, encoding="utf-8")
    print(f"\nWrote HTML report ({len(html_doc):,} bytes) to {out_path}")
    print(f"-> open it in a browser for the foldable what/why/how on every recommendation.")

    if not args.no_open:
        try:
            if sys.platform == "darwin":
                subprocess.run(["open", str(out_path)], check=False)
            elif sys.platform.startswith("linux"):
                subprocess.run(["xdg-open", str(out_path)], check=False)
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
