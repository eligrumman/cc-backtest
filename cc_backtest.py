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
  <circle cx="{cx}" cy="{cy}" r="{r}" class="score-track" fill="none" stroke-width="11"></circle>
  <circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke-width="11" stroke="{color}"
    stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{offset:.2f}"
    transform="rotate(-90 {cx} {cy})" class="score-arc"></circle>
  <text x="100" y="94" text-anchor="middle" class="score-number" fill="{color}">{score:.0f}</text>
  <text x="100" y="120" text-anchor="middle" class="score-grade">grade {esc(grade)}</text>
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

@font-face {
  font-family: 'Fraunces';
  font-style: normal;
  font-weight: 600;
  font-display: swap;
  src: url(data:font/woff2;base64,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) format('woff2');
}
@font-face {
  font-family: 'Public Sans';
  font-style: normal;
  font-weight: 400 600;
  font-display: swap;
  src: url(data:font/woff2;base64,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) format('woff2');
}
@font-face {
  font-family: 'IBM Plex Mono';
  font-style: normal;
  font-weight: 400;
  font-display: swap;
  src: url(data:font/woff2;base64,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) format('woff2');
}
@font-face {
  font-family: 'IBM Plex Mono';
  font-style: normal;
  font-weight: 500;
  font-display: swap;
  src: url(data:font/woff2;base64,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) format('woff2');
}

:root {
  --font-display: 'Fraunces', Georgia, 'Iowan Old Style', serif;
  --font-body: 'Public Sans', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  --font-mono: 'IBM Plex Mono', 'SFMono-Regular', Menlo, Consolas, monospace;

  --bg: #f5f3ee;
  --card-bg: #fffefb;
  --text: #201e1a;
  --text-dim: #6f6a60;
  --border: #e4dfd2;
  --accent: #33517d;
  --accent-soft: #e8edf4;

  --good: #1c7a4e;
  --good-bg: #e5f2ea;
  --warn-fg: #96540a;
  --warn-bg: #fbeee0;

  --score-a: #1c7a4e;
  --score-b: #6b8f1f;
  --score-c: #c08a1a;
  --score-d: #c66a1c;
  --score-f: #b23b34;

  --badge-proven-bg: #1c7a4e;
  --badge-proven-fg: #ffffff;
  --badge-estimated-bg: #e5eaf4;
  --badge-estimated-fg: #33517d;
  --badge-flagged-bg: #ece9e1;
  --badge-flagged-fg: #6f6a60;

  --warn-bg-row: #fbeee0;
  --warn-fg-row: #96540a;
  --bar-track: #eae6db;
  --bar-fill: #33517d;
  --save-color: #1c7a4e;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #18191a;
    --card-bg: #212224;
    --text: #ece8e0;
    --text-dim: #9e988c;
    --border: #34342f;
    --accent: #8ba8d6;
    --accent-soft: #26344a;

    --good: #4fbf88;
    --good-bg: #163326;
    --warn-fg: #e2a355;
    --warn-bg: #3a2c15;

    --badge-estimated-bg: #26344a;
    --badge-estimated-fg: #b7c9e6;
    --badge-flagged-bg: #2b2b28;
    --badge-flagged-fg: #9e988c;

    --warn-bg-row: #3a2c15;
    --warn-fg-row: #e2a355;
    --bar-track: #2b2c2b;
    --bar-fill: #8ba8d6;
    --save-color: #4fbf88;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #18191a;
  --card-bg: #212224;
  --text: #ece8e0;
  --text-dim: #9e988c;
  --border: #34342f;
  --accent: #8ba8d6;
  --accent-soft: #26344a;

  --good: #4fbf88;
  --good-bg: #163326;
  --warn-fg: #e2a355;
  --warn-bg: #3a2c15;

  --badge-estimated-bg: #26344a;
  --badge-estimated-fg: #b7c9e6;
  --badge-flagged-bg: #2b2b28;
  --badge-flagged-fg: #9e988c;

  --warn-bg-row: #3a2c15;
  --warn-fg-row: #e2a355;
  --bar-track: #2b2c2b;
  --bar-fill: #8ba8d6;
  --save-color: #4fbf88;
  color-scheme: dark;
}

* { box-sizing: border-box; }
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}

html { text-size-adjust: 100%; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--font-body);
  font-size: 15px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}

:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

.page { max-width: 1080px; margin: 0 auto; padding: 32px 20px 72px; }

h1, h2, h3, h4 { font-family: var(--font-display); font-weight: 600; text-wrap: balance; }

.hero {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 30px 32px;
  margin-bottom: 22px;
  box-shadow: 0 1px 2px rgba(20, 18, 12, 0.03);
}
.hero-top { display: flex; gap: 36px; align-items: center; flex-wrap: wrap; }
.hero-score { flex: 0 0 auto; text-align: center; max-width: 210px; }
.score-dial { width: 172px; height: 172px; }
.score-track { stroke: var(--bar-track); }
.score-number {
  font-family: var(--font-display);
  font-size: 50px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.score-grade {
  font-family: var(--font-mono);
  font-size: 12px;
  fill: var(--text-dim);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
.score-caption { font-size: 12px; color: var(--text-dim); margin-top: 6px; line-height: 1.5; }

.hero-copy { flex: 1 1 340px; min-width: 280px; max-width: 65ch; }
.hero-line { font-size: 18px; line-height: 1.55; margin-bottom: 12px; }
.hero-line strong { font-family: var(--font-mono); font-weight: 500; font-variant-numeric: tabular-nums slashed-zero; }
.save-amount { color: var(--save-color); font-weight: 600; }
.tag-proven { color: var(--badge-proven-bg); font-family: var(--font-body); font-weight: 600; font-variant-numeric: normal; }
.hero-line-estimated {
  font-size: 14px;
  color: var(--text-dim);
  border-top: 1px dashed var(--border);
  padding-top: 12px;
}
.hero-estimated-tag { font-size: 11px; opacity: 0.85; font-family: var(--font-body); }
.hero-meta { font-family: var(--font-mono); font-size: 12px; color: var(--text-dim); margin-top: 10px; letter-spacing: 0.01em; }

main { display: flex; flex-direction: column; gap: 22px; }

.card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 22px 24px;
}
.card h2 { margin: 0 0 8px; font-size: 20px; letter-spacing: -0.005em; }
.section-note { font-size: 13px; color: var(--text-dim); line-height: 1.55; margin: 0 0 16px; max-width: 72ch; }

.table-scroll { overflow-x: auto; }

.reco-table { border-collapse: collapse; width: 100%; font-size: 14px; min-width: 640px; }
.reco-table thead th {
  text-align: left; font-family: var(--font-mono); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--text-dim); border-bottom: 1px solid var(--border); padding: 9px 10px;
}
.strat-row { cursor: pointer; border-bottom: 1px solid var(--border); }
.strat-row:hover { background: var(--accent-soft); }
.strat-row td { padding: 11px 10px; vertical-align: top; }
.col-expand { width: 22px; }
.chevron { display: inline-block; transition: transform 0.15s ease; color: var(--text-dim); }
.strat-row.open .chevron { transform: rotate(90deg); }
.strat-title { font-weight: 600; letter-spacing: -0.003em; }
.strat-id { font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); }
.col-money { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums slashed-zero; white-space: nowrap; }
.col-alone { color: var(--text-dim); }
.row-warning {
  margin-top: 5px; font-size: 11.5px; background: var(--warn-bg-row); color: var(--warn-fg-row);
  padding: 3px 7px; border-radius: 6px; display: inline-block;
}

.strat-detail-row td { padding: 0; border-bottom: 1px solid var(--border); }
.strat-detail { padding: 16px 18px 20px 34px; background: var(--accent-soft); }
.detail-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 14px; }
.detail-block h4 { font-family: var(--font-body); margin: 0 0 5px; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-dim); font-weight: 600; }
.detail-block p { margin: 0; font-size: 13.5px; line-height: 1.6; max-width: 60ch; }
.detail-drilldown { margin-top: 8px; }

.badge {
  display: inline-block; font-family: var(--font-mono); font-size: 10.5px; font-weight: 500; letter-spacing: 0.04em;
  padding: 3px 8px; border-radius: 999px; text-transform: uppercase; margin-right: 4px;
}
.badge-proven { background: var(--badge-proven-bg); color: var(--badge-proven-fg); }
.badge-estimated { background: var(--badge-estimated-bg); color: var(--badge-estimated-fg); }
.badge-flagged { background: var(--badge-flagged-bg); color: var(--badge-flagged-fg); }
.conf-badge { background: transparent; border: 1px solid var(--border); color: var(--text-dim); font-weight: 500; }

.table-footnote { font-family: var(--font-mono); font-size: 11.5px; color: var(--text-dim); margin: 12px 0 0; font-variant-numeric: tabular-nums; }

.breakdown-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 22px; }
.breakdown-grid h3 { font-family: var(--font-body); font-size: 12px; margin: 0 0 10px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600; }

.bar-chart { display: flex; flex-direction: column; gap: 7px; }
.bar-row { display: grid; grid-template-columns: 112px 1fr 84px; align-items: center; gap: 9px; font-size: 12.5px; }
.bar-label { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text-dim); }
.bar-track { background: var(--bar-track); border-radius: 4px; height: 9px; overflow: hidden; }
.bar-fill { background: var(--bar-fill); height: 100%; border-radius: 4px; }
.bar-value { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

.callout-list { margin: 0; padding-left: 19px; font-size: 13.5px; line-height: 1.65; max-width: 72ch; }
.callout-list li { margin-bottom: 7px; }

.kv-block { display: flex; flex-direction: column; gap: 3px; }
.kv-row { display: flex; gap: 6px; font-size: 12.5px; }
.kv-key { color: var(--text-dim); min-width: 140px; }
.kv-val { flex: 1; word-break: break-word; font-variant-numeric: tabular-nums; }
.kv-empty { color: var(--text-dim); font-style: italic; }
.kv-list { margin: 2px 0; padding-left: 16px; font-size: 12.5px; }

.mini-table { border-collapse: collapse; font-size: 12px; width: 100%; font-variant-numeric: tabular-nums; }
.mini-table th, .mini-table td { border-bottom: 1px solid var(--border); padding: 5px 8px; text-align: left; white-space: nowrap; }
.mini-table th { font-family: var(--font-mono); color: var(--text-dim); font-weight: 500; text-transform: uppercase; font-size: 10.5px; letter-spacing: 0.04em; }

.detail-field { margin-bottom: 11px; }
.detail-field-key { font-size: 11px; text-transform: uppercase; color: var(--text-dim); letter-spacing: 0.05em; margin-bottom: 3px; font-weight: 600; }

.page-footer { text-align: center; font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); margin-top: 32px; letter-spacing: 0.01em; }

@media (max-width: 640px) {
  .hero-top { flex-direction: column; align-items: flex-start; }
  .bar-row { grid-template-columns: 80px 1fr 64px; }
}

.basics-strip {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 12px 18px;
  margin-bottom: 22px;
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
.basics-strip ul { margin: 11px 0 2px; padding-left: 19px; line-height: 1.65; }
.basics-strip li { margin-bottom: 5px; }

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
  font-family: var(--font-body);
  font-size: 11.5px;
  font-weight: 400;
  line-height: 1.45;
  padding: 8px 10px;
  border-radius: 8px;
  width: max-content;
  max-width: 260px;
  white-space: normal;
  text-transform: none;
  letter-spacing: normal;
  box-shadow: 0 6px 18px rgba(20, 18, 12, 0.22);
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
