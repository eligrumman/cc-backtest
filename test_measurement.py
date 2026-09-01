#!/usr/bin/env python3
"""
tools/backtest/test_measurement.py — measurement/pricing correctness lock-in
for the Claude Code token-spend backtester.

Pure stdlib unittest. Every fixture is SYNTHETIC (in-memory dataclasses,
tiny temp JSONL/SKILL.md files) — this suite NEVER reads real ~/.claude
data, so it is deterministic, fast, offline, and safe to commit publicly.

Run:
    python3 -m unittest test_measurement -v
    python3 test_measurement.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_CACHE_SCAN_DIR = Path(__file__).resolve().parent.parent / "cache-scan"
sys.path.insert(0, str(_CACHE_SCAN_DIR))

from core import (  # noqa: E402
    Turn,
    Session,
    base_rate,
    norm_model,
    dedup_key,
    READ_MULT,
    WRITE_MULT_1H,
    WRITE_MULT_5M,
    OUTPUT_MULT,
    SONNET5_PRICE_CHANGE_DATE,
)
from strategy_base import (  # noqa: E402
    Strategy,
    StrategyResult,
    deep_copy_sessions,
    total_cost,
    total_tokens,
)
from stack import run_stack  # noqa: E402
from context import BacktestContext  # noqa: E402

from cache_scan import extract_assistant_turns  # noqa: E402

import strat_estimated  # noqa: E402
import strat_cache  # noqa: E402
import strat_behavior  # noqa: E402


# =============================================================================
# helpers
# =============================================================================


def mk_turn(
    model="claude-sonnet-5-20260601",
    ts=None,
    input_tokens=0,
    output_tokens=0,
    cache_read=0,
    cache_create_1h=0,
    cache_create_5m=0,
    prefix_tokens=None,
    gap_seconds=None,
    cache_miss_after_gap=False,
    transcript_kind="main",
    is_compaction=False,
):
    if ts is None:
        ts = datetime(2026, 8, 15, 12, 0, 0, tzinfo=timezone.utc)
    if prefix_tokens is None:
        prefix_tokens = cache_read + cache_create_1h + cache_create_5m
    return Turn(
        model=model,
        ts=ts,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read=cache_read,
        cache_create_1h=cache_create_1h,
        cache_create_5m=cache_create_5m,
        prefix_tokens=prefix_tokens,
        gap_seconds=gap_seconds,
        cache_miss_after_gap=cache_miss_after_gap,
        transcript_kind=transcript_kind,
        is_compaction=is_compaction,
    )


def mk_session(session_id, turns, project="proj", path="", transcript_kind="main"):
    ts_values = [t.ts for t in turns if t.ts is not None]
    start_ts = min(ts_values) if ts_values else None
    end_ts = max(ts_values) if ts_values else None
    return Session(
        session_id=session_id,
        project=project,
        path=path,
        transcript_kind=transcript_kind,
        model_mix={},
        turns=turns,
        start_ts=start_ts,
        end_ts=end_ts,
        n_turns=len(turns),
        compaction_events=[],
        max_prefix=max((t.prefix_tokens for t in turns), default=0),
        total_split_cost=sum(t.split_cost() for t in turns),
    )


def write_jsonl(path: Path, lines: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for d in lines:
            fh.write(json.dumps(d) + "\n")


# =============================================================================
# 1. cumulative streaming usage: MAX per field, not sum
# =============================================================================


class TestCumulativeStreaming(unittest.TestCase):
    def test_cumulative_streaming_max_not_sum(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "session.jsonl"
            write_jsonl(
                p,
                [
                    {
                        "type": "assistant",
                        "timestamp": "2026-08-15T12:00:00.000Z",
                        "sessionId": "s1",
                        "uuid": "u1",
                        "requestId": "req_same",
                        "message": {
                            "id": "msg_1",
                            "model": "claude-sonnet-5-20260601",
                            "usage": {
                                "input_tokens": 10,
                                "cache_read_input_tokens": 100,
                                "cache_creation_input_tokens": 0,
                                "output_tokens": 5,
                            },
                        },
                    },
                    {
                        "type": "assistant",
                        "timestamp": "2026-08-15T12:00:01.000Z",
                        "sessionId": "s1",
                        "uuid": "u2",
                        "requestId": "req_same",
                        "message": {
                            "id": "msg_1",
                            "model": "claude-sonnet-5-20260601",
                            "usage": {
                                "input_tokens": 10,
                                "cache_read_input_tokens": 250,
                                "cache_creation_input_tokens": 0,
                                "output_tokens": 12,
                            },
                        },
                    },
                ],
            )
            raw_turns = extract_assistant_turns(p)
            self.assertEqual(len(raw_turns), 1, "same requestId must collapse into ONE turn")
            turn = raw_turns[0]
            self.assertEqual(
                turn["cache_read_input_tokens"],
                250,
                "final cache_read must be the MAX of streaming chunks (250), not the sum (350)",
            )
            self.assertNotEqual(turn["cache_read_input_tokens"], 350)
            self.assertEqual(turn["output_tokens"], 12, "output_tokens is also a running total -> MAX")


# =============================================================================
# 2. split_cost multipliers + no >200k premium
# =============================================================================


class TestSplitCost(unittest.TestCase):
    def test_split_cost_multipliers(self):
        ts = datetime(2026, 8, 15, tzinfo=timezone.utc)  # before price change -> rate 2.0
        t = mk_turn(
            model="claude-sonnet-5-20260601",
            ts=ts,
            input_tokens=1000,
            output_tokens=200,
            cache_read=5000,
            cache_create_1h=300,
            cache_create_5m=400,
        )
        r = base_rate(t.model, ts)
        self.assertEqual(r, 2.0)
        expected = r * (
            t.input_tokens * 1.0
            + t.cache_read * READ_MULT
            + t.cache_create_5m * WRITE_MULT_5M
            + t.cache_create_1h * WRITE_MULT_1H
            + t.output_tokens * OUTPUT_MULT
        ) / 1e6
        self.assertAlmostEqual(t.split_cost(), expected, places=12)

    def test_no_over_200k_premium(self):
        ts = datetime(2026, 8, 15, tzinfo=timezone.utc)
        small = mk_turn(model="claude-sonnet-5-20260601", ts=ts, input_tokens=1000)
        big = mk_turn(model="claude-sonnet-5-20260601", ts=ts, input_tokens=300_000)
        # per-token rate must be identical regardless of prefix size
        self.assertAlmostEqual(small.split_cost() / small.input_tokens, big.split_cost() / big.input_tokens, places=15)


# =============================================================================
# 3. base_rate is date-aware, with an exact boundary check
# =============================================================================


class TestBaseRateDateAware(unittest.TestCase):
    def test_sonnet5_boundary(self):
        before = datetime(2026, 8, 31, 23, 59, 59, tzinfo=timezone.utc)
        after = datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc)
        self.assertEqual(base_rate("claude-sonnet-5-20260601", before), 2.0)
        self.assertEqual(base_rate("claude-sonnet-5-20260601", after), 3.0)
        # SONNET5_PRICE_CHANGE_DATE sanity
        self.assertEqual(SONNET5_PRICE_CHANGE_DATE.isoformat(), "2026-09-01")

    def test_other_models_static(self):
        ts = datetime(2026, 9, 1, tzinfo=timezone.utc)
        self.assertEqual(base_rate("claude-opus-4-8", ts), 5.0)
        self.assertEqual(base_rate("claude-sonnet-4-5", ts), 3.0)
        self.assertEqual(base_rate("claude-haiku-4-5", ts), 1.0)
        self.assertEqual(base_rate("fable-1", ts), 10.0)
        self.assertEqual(base_rate("gpt-4o", ts), 0.0)
        self.assertEqual(base_rate("gemini-2.5-pro", ts), 0.0)
        self.assertEqual(base_rate(None, ts), 0.0)


# =============================================================================
# 4. dedup_key distinguishes turns / collapses true streaming duplicates
# =============================================================================


class TestDedupKey(unittest.TestCase):
    def test_dedup_key_distinguishes_by_request_id(self):
        # Same messageId, DIFFERENT requestId (as would occur if a main
        # transcript and a subagent transcript happened to reuse a
        # messageId) must NOT collapse to the same key.
        rec_main = {"requestId": "req_main_1"}
        rec_sub = {"requestId": "req_sub_1"}
        msg = {"id": "msg_shared"}
        key_main = dedup_key(rec_main, msg)
        key_sub = dedup_key(rec_sub, msg)
        self.assertNotEqual(key_main, key_sub, "different requestId must not collapse into one turn")

    def test_dedup_key_collapses_true_streaming_duplicate(self):
        # Same (messageId, requestId) pair -> same key -> collapses (this is
        # the genuine "streaming duplicate/replay" case load_sessions relies
        # on for its global seen_keys set).
        rec = {"requestId": "req_x"}
        msg = {"id": "msg_x"}
        k1 = dedup_key(dict(rec), dict(msg))
        k2 = dedup_key(dict(rec), dict(msg))
        self.assertEqual(k1, k2)

    def test_dedup_key_none_when_missing_ids(self):
        self.assertIsNone(dedup_key({}, {}))
        self.assertIsNone(dedup_key({"requestId": "r"}, {}))


# =============================================================================
# 5. SKILL.md frontmatter description parsing (plain / quoted / block scalar)
# =============================================================================


class TestPreambleFrontmatter(unittest.TestCase):
    def _write_skill(self, dirpath: Path, name: str, content: str) -> Path:
        skill_dir = dirpath / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        p = skill_dir / "SKILL.md"
        p.write_text(content, encoding="utf-8")
        return p

    def test_plain_quoted_and_block_scalar_descriptions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            plain = self._write_skill(
                root, "plain-skill",
                "---\nname: plain-skill\ndescription: foo bar baz\n---\nbody\n",
            )
            quoted = self._write_skill(
                root, "quoted-skill",
                '---\nname: quoted-skill\ndescription: "foo bar baz qux"\n---\nbody\n',
            )
            block_desc = "This is a long multi line description that spans several lines of text."
            block = self._write_skill(
                root, "block-skill",
                "---\nname: block-skill\ndescription: |\n  This is a long multi line description that\n  spans several lines of text.\n---\nbody\n",
            )

            desc_plain = strat_estimated._extract_frontmatter_description(str(plain))
            desc_quoted = strat_estimated._extract_frontmatter_description(str(quoted))
            desc_block = strat_estimated._extract_frontmatter_description(str(block))

            self.assertEqual(desc_plain, "foo bar baz")
            self.assertEqual(desc_quoted, "foo bar baz qux")
            # block scalar must capture the FULL joined text, not just the
            # first line ("This is a long multi line description that")
            self.assertIn("spans several lines of text", desc_block)
            self.assertNotEqual(desc_block.strip(), "This is a long multi line description that")

    def test_catalog_token_estimate_matches_chars_over_4(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            desc = "x" * 400  # 400 chars
            skill_path = self._write_skill(
                root, "big-skill",
                f"---\nname: big-skill\ndescription: {desc}\n---\nbody\n",
            )
            ctx = BacktestContext(
                window="7d",
                projects_dir=root,
                live_skills={
                    "skills": [{"name": "big-skill", "path": str(skill_path), "desc_chars": 5}],
                    "plugin_skills": [],
                    "global_claude_md": None,
                    "project_claude_mds": [],
                },
            )
            total_tokens_est, per_skill, meta = strat_estimated._catalog_tokens_per_prompt(ctx)
            # line_tokens = (len(name) + desc_chars + 2) / 4.0
            expected = (len("big-skill") + 400 + 2) / 4.0
            self.assertAlmostEqual(total_tokens_est, expected, places=6)
            # tolerance check: chars/4 approximation is within 20% of a plain
            # chars/4 estimate of the raw description length
            approx = len(desc) / 4.0
            self.assertLess(abs(total_tokens_est - approx) / approx, 0.2)


# =============================================================================
# 6. repeated-flow clustering on REAL first-user-prompts (difflib >= 0.8)
# =============================================================================


class TestRepeatedFlows(unittest.TestCase):
    def _write_transcript(self, path: Path, first_user_text: str) -> None:
        write_jsonl(
            path,
            [
                {
                    "type": "user",
                    "timestamp": "2026-08-15T12:00:00.000Z",
                    "message": {"content": first_user_text},
                },
                {
                    "type": "assistant",
                    "timestamp": "2026-08-15T12:00:05.000Z",
                    "message": {
                        "model": "claude-sonnet-5-20260601",
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 50,
                            "cache_read_input_tokens": 1000,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                },
            ],
        )

    def test_clusters_similar_ignores_unrelated_no_mega_cluster(self):
        strat_estimated._FIRST_USER_TEXT_CACHE.clear()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions = []

            similar_texts = [
                "Please fix the login bug in auth.py where the token expires early",
                "Please fix the login bug in auth.py where the token expires too early",
                "Please fix the login bug in auth.py where the token expires super early",
            ]
            unrelated_texts = [
                "Write a poem about the ocean and its many creatures",
                "Explain quantum entanglement to a five year old in simple terms",
            ]

            for i, text in enumerate(similar_texts):
                p = root / f"sim_{i}.jsonl"
                self._write_transcript(p, text)
                t = mk_turn(cache_read=1000, input_tokens=100, output_tokens=50)
                sessions.append(mk_session(f"sim_{i}", [t], project="proj", path=str(p)))

            for i, text in enumerate(unrelated_texts):
                p = root / f"unrel_{i}.jsonl"
                self._write_transcript(p, text)
                t = mk_turn(cache_read=1000, input_tokens=100, output_tokens=50)
                sessions.append(mk_session(f"unrel_{i}", [t], project="proj", path=str(p)))

            strat = strat_estimated.RepeatedFlowsStrategy()
            clusters = strat._cluster(sessions)

            self.assertEqual(len(clusters), 1, "exactly one cluster should form")
            cluster = clusters[0]
            self.assertEqual(cluster["count"], 3, "only the 3 near-identical sessions should cluster")
            clustered_ids = set(cluster["session_ids"])
            self.assertEqual(clustered_ids, {"sim_0", "sim_1", "sim_2"})
            for i in range(2):
                self.assertNotIn(f"unrel_{i}", clustered_ids, "unrelated sessions must not join the cluster")
            self.assertNotEqual(cluster["count"], len(sessions), "must not form one mega-cluster of everything")

            baseline = total_cost(sessions)
            transformed = strat.transform(sessions)
            after = total_cost(transformed)
            self.assertGreater(baseline - after, 0, "RECOVER_FRACTION must be applied producing a positive saving")

            # verify RECOVER_FRACTION_ASSUMED is actually what drives the math:
            # exactly 2 of the 3 clustered sessions get discounted (first kept
            # at full cost), each turn's tokens scaled by (1 - RECOVER_FRACTION_ASSUMED)
            frac = strat_estimated.RECOVER_FRACTION_ASSUMED
            kept_full = {cluster["session_ids"][0]}
            discounted = set(cluster["session_ids"][1:])
            for s_before, s_after in zip(sessions, transformed):
                if s_before.session_id in discounted:
                    for tb, ta in zip(s_before.turns, s_after.turns):
                        self.assertEqual(ta.cache_read, int(tb.cache_read * (1 - frac)))
                elif s_before.session_id in kept_full:
                    for tb, ta in zip(s_before.turns, s_after.turns):
                        self.assertEqual(ta.cache_read, tb.cache_read)


# =============================================================================
# 7. long_sessions concentration must be flagged, not presented as generalizable
# =============================================================================


class TestLongSessionsConcentration(unittest.TestCase):
    def test_concentration_is_flagged(self):
        # One session responsible for ~99% of the total recoverable saving;
        # four other sessions barely over threshold contributing ~1%.
        threshold = strat_behavior.BLOAT_THRESHOLD_TOKENS
        big_turn = mk_turn(cache_read=2_000_000, prefix_tokens=threshold + 1)
        big_session = mk_session("big", [big_turn])

        small_sessions = []
        for i in range(4):
            t = mk_turn(cache_read=100, prefix_tokens=threshold + 1)
            small_sessions.append(mk_session(f"small_{i}", [t]))

        sessions = [big_session] + small_sessions
        strat = strat_behavior.LongSessionsStrategy()
        result = strat.analyze(sessions, ctx=None)

        offenders = result.details["worst_offenders"]
        total_recoverable = sum(o["est_recoverable_usd"] for o in offenders)
        top1_share = max(o["est_recoverable_usd"] for o in offenders) / total_recoverable if total_recoverable else 0

        self.assertGreater(top1_share, 0.9, "fixture setup: one session should dominate the saving")

        # CORRECT expected behavior: when one session accounts for the vast
        # majority of the claimed saving, the result must not present a
        # blanket "medium" confidence as if the saving generalizes across
        # the fleet -- confidence should drop (e.g. to "low") or details
        # should carry an explicit concentration warning.
        has_concentration_note = any(
            "concentrat" in str(k).lower() or "concentrat" in str(v).lower()
            for k, v in result.details.items()
        )
        self.assertTrue(
            result.confidence == "low" or has_concentration_note,
            "BUG: long_sessions reports confidence="
            f"{result.confidence!r} with no concentration warning in details "
            f"even though one session accounts for {top1_share:.1%} of the "
            "claimed saving -- this misrepresents a single-session outlier "
            "as a generalizable fleet-wide optimization.",
        )


# =============================================================================
# 8. keep-warm excludes subagent/workflow (hardcoded 5m TTL) sessions
# =============================================================================


class TestKeepWarmExcludesSubagent(unittest.TestCase):
    def test_subagent_zero_main_positive(self):
        gap = 9 * 3600.0  # 9h gap > 1h TTL
        ts0 = datetime(2026, 8, 15, 0, 0, 0, tzinfo=timezone.utc)
        ts1 = ts0 + timedelta(seconds=gap)

        # main session: idle gap > TTL, cache_miss_after_gap True, real rebuild tokens
        main_turns = [
            mk_turn(ts=ts0, cache_create_1h=50_000, transcript_kind="main"),
            mk_turn(
                ts=ts1,
                cache_create_1h=50_000,
                gap_seconds=gap,
                cache_miss_after_gap=True,
                transcript_kind="main",
            ),
        ]
        main_session = mk_session("main1", main_turns, transcript_kind="main")

        # subagent session: identical shape, but hardcoded 5m TTL -> not keep-warmable
        sub_turns = [
            mk_turn(ts=ts0, cache_create_5m=50_000, transcript_kind="subagent"),
            mk_turn(
                ts=ts1,
                cache_create_5m=50_000,
                gap_seconds=gap,
                cache_miss_after_gap=True,
                transcript_kind="subagent",
            ),
        ]
        sub_session = mk_session("sub1", sub_turns, transcript_kind="subagent")

        strat = strat_cache.KeepWarmStrategy()

        sub_res = strat.analyze([sub_session], ctx=None)
        sub_before = total_cost([sub_session])
        sub_after = total_cost(strat.transform([sub_session]))
        self.assertAlmostEqual(sub_before - sub_after, 0.0, places=9, msg="subagent sessions must yield ZERO keep-warm saving")

        main_before = total_cost([main_session])
        main_after = total_cost(strat.transform([main_session]))
        self.assertGreater(main_before - main_after, 0.0, "an equivalent main session with an 8h+ gap must yield >0 saving")


# =============================================================================
# 9. sum(marginal_saving_usd) == baseline - optimized_all
# =============================================================================


class _HalveCacheRead(Strategy):
    id = "mock-halve-cache-read"
    title = "mock"
    tier = "proven"
    priority = 0

    def transform(self, sessions):
        out = deep_copy_sessions(sessions)
        for s in out:
            for t in s.turns:
                t.cache_read = t.cache_read // 2
        return out

    def analyze(self, sessions, ctx):
        return StrategyResult(id=self.id, title=self.title, tier=self.tier, confidence="high")


class _ZeroFiveMinWrites(Strategy):
    id = "mock-zero-5m-writes"
    title = "mock"
    tier = "proven"
    priority = 1

    def transform(self, sessions):
        out = deep_copy_sessions(sessions)
        for s in out:
            for t in s.turns:
                t.cache_create_5m = 0
        return out

    def analyze(self, sessions, ctx):
        return StrategyResult(id=self.id, title=self.title, tier=self.tier, confidence="high")


class _HalveInputEstimated(Strategy):
    """An ESTIMATED-tier strategy that DOES save money (used to prove the
    proven-headline never blends in estimated savings)."""

    id = "mock-halve-input-estimated"
    title = "mock"
    tier = "estimated"
    priority = 20

    def transform(self, sessions):
        out = deep_copy_sessions(sessions)
        for s in out:
            for t in s.turns:
                t.input_tokens = t.input_tokens // 2
        return out

    def analyze(self, sessions, ctx):
        return StrategyResult(id=self.id, title=self.title, tier=self.tier, confidence="low")


class _NarrativeOnlyFlagged(Strategy):
    id = "mock-flagged"
    title = "mock"
    tier = "flagged"
    priority = 99

    def transform(self, sessions):
        return deep_copy_sessions(sessions)

    def analyze(self, sessions, ctx):
        return StrategyResult(id=self.id, title=self.title, tier=self.tier, confidence="low")


def _make_stack_fixture():
    ts = datetime(2026, 8, 15, tzinfo=timezone.utc)
    turns = [
        mk_turn(ts=ts, input_tokens=10_000, output_tokens=2_000, cache_read=40_000, cache_create_5m=8_000),
        mk_turn(ts=ts, input_tokens=20_000, output_tokens=3_000, cache_read=60_000, cache_create_1h=5_000),
    ]
    return [mk_session("s1", turns)]


class TestMarginalSumIdentity(unittest.TestCase):
    def test_marginal_sum_equals_total_saving(self):
        sessions = _make_stack_fixture()
        strategies = [_HalveCacheRead(), _ZeroFiveMinWrites(), _NarrativeOnlyFlagged()]
        result = run_stack(sessions, strategies, ctx=None)

        marginal_sum = sum(r.marginal_saving_usd for r in result["results"])
        expected_total = result["baseline_usd"] - result["optimized_usd_all"]
        self.assertAlmostEqual(marginal_sum, expected_total, delta=1e-6)


# =============================================================================
# 10. transform() must never mutate the input sessions
# =============================================================================


class TestTransformNoMutation(unittest.TestCase):
    def test_no_strategy_mutates_input(self):
        sessions = _make_stack_fixture()
        cost_before = total_cost(sessions)
        tokens_before = total_tokens(sessions)

        all_strategies = [
            _HalveCacheRead(),
            _ZeroFiveMinWrites(),
            _HalveInputEstimated(),
            _NarrativeOnlyFlagged(),
            strat_cache.KeepWarmStrategy(),
            strat_behavior.LongSessionsStrategy(),
        ]
        for strat in all_strategies:
            strat.transform(sessions)

        cost_after = total_cost(sessions)
        tokens_after = total_tokens(sessions)
        self.assertEqual(cost_before, cost_after, f"{strat} mutated input session cost")
        self.assertEqual(tokens_before, tokens_after, "a transform mutated input session tokens")


# =============================================================================
# 11. ephemeral 1h/5m creation split priced at their own multipliers
# =============================================================================


class TestEphemeralSplit(unittest.TestCase):
    def test_1h_and_5m_priced_separately(self):
        ts = datetime(2026, 8, 15, tzinfo=timezone.utc)
        t = mk_turn(ts=ts, cache_create_1h=1000, cache_create_5m=1000)
        r = base_rate(t.model, ts)
        cost = t.split_cost()
        expected = (1000 * WRITE_MULT_1H * r + 1000 * WRITE_MULT_5M * r) / 1e6
        self.assertAlmostEqual(cost, expected, places=12)

        # If both buckets were incorrectly lumped at the SAME rate (e.g. both
        # priced at 1h's 2.0x), the cost would be higher than reality.
        wrong_lumped = (2000 * WRITE_MULT_1H * r) / 1e6
        self.assertNotAlmostEqual(cost, wrong_lumped, places=6)

        # Isolate each bucket to make sure each multiplier is independently correct.
        only_1h = mk_turn(ts=ts, cache_create_1h=1000, cache_create_5m=0)
        only_5m = mk_turn(ts=ts, cache_create_1h=0, cache_create_5m=1000)
        self.assertAlmostEqual(only_1h.split_cost(), 1000 * WRITE_MULT_1H * r / 1e6, places=12)
        self.assertAlmostEqual(only_5m.split_cost(), 1000 * WRITE_MULT_5M * r / 1e6, places=12)
        self.assertGreater(only_1h.split_cost(), only_5m.split_cost(), "1h TTL bucket must cost more than 5m")


# =============================================================================
# 12. proven headline uses ONLY proven cost; estimated never folded in
# =============================================================================


class TestProvenVsEstimatedNotBlended(unittest.TestCase):
    def test_proven_headline_excludes_estimated_savings(self):
        sessions = _make_stack_fixture()
        strategies = [_HalveCacheRead(), _HalveInputEstimated()]
        result = run_stack(sessions, strategies, ctx=None)

        # The estimated strategy saves real money (halving input_tokens), so
        # optimized_usd_all (includes estimated) must be strictly less than
        # optimized_usd_proven (proven-only chain used for score/headline).
        self.assertLess(result["optimized_usd_all"], result["optimized_usd_proven"])
        self.assertNotAlmostEqual(result["optimized_usd_all"], result["optimized_usd_proven"], places=6)

        # score must be computed from optimized_usd_proven / baseline_usd only
        expected_score = max(0.0, min(100.0, result["optimized_usd_proven"] / result["baseline_usd"] * 100.0))
        self.assertAlmostEqual(result["score"], expected_score, places=9)

        self.assertGreater(result["estimated_additional_usd"], 0.0)


# =============================================================================
# 13. --out defaults to cwd/report.html, never a path relative to __file__
# =============================================================================


class TestDefaultOutIsCwd(unittest.TestCase):
    def test_default_out_is_cwd(self):
        import backtest as backtest_module

        resolved = backtest_module.resolve_out_path(None)
        self.assertEqual(resolved, Path.cwd() / "report.html")

        # Must be derived from Path.cwd(), NOT from the module's __file__
        # location (this is what breaks under process substitution, where
        # __file__ resolves to something like /dev/fd/11).
        with tempfile.TemporaryDirectory() as td:
            old_cwd = Path.cwd()
            try:
                import os

                os.chdir(td)
                resolved2 = backtest_module.resolve_out_path(None)
                self.assertEqual(resolved2, Path(td).resolve() / "report.html")
                self.assertNotEqual(resolved2.parent, Path(backtest_module.__file__).resolve().parent)
            finally:
                os.chdir(old_cwd)

    def test_default_out_is_cwd_cc_backtest(self):
        import cc_backtest

        resolved = cc_backtest.resolve_out_path(None)
        self.assertEqual(resolved, Path.cwd() / "report.html")

    def test_explicit_relative_out_resolves_against_cwd(self):
        import backtest as backtest_module

        resolved = backtest_module.resolve_out_path("myreport.html")
        self.assertEqual(resolved, Path.cwd() / "myreport.html")


# =============================================================================
# 14. a strategy that would INCREASE cost after higher-priority strategies
#     must be skipped in the marginal chain, not reported as a negative saving
# =============================================================================


class _CostIncreasingStrategy(Strategy):
    """A strategy whose transform makes the token stream MORE expensive.
    Simulates e.g. autocompact re-summarizing an already-shrunk stream and
    net-adding tokens vs. the pre-transform state."""

    id = "mock-cost-increasing"
    title = "mock"
    tier = "proven"
    priority = 10

    def transform(self, sessions):
        out = deep_copy_sessions(sessions)
        for s in out:
            for t in s.turns:
                t.output_tokens += 50_000
        return out

    def analyze(self, sessions, ctx):
        return StrategyResult(id=self.id, title=self.title, tier=self.tier, confidence="high")


class TestNegativeMarginalSkipped(unittest.TestCase):
    def test_negative_marginal_skipped(self):
        sessions = _make_stack_fixture()
        strategies = [_HalveCacheRead(), _CostIncreasingStrategy()]
        result = run_stack(sessions, strategies, ctx=None)

        by_id = {r.id: r for r in result["results"]}
        bad = by_id[_CostIncreasingStrategy.id]

        self.assertEqual(bad.marginal_saving_usd, 0.0)
        self.assertEqual(bad.marginal_saving_tokens, 0)
        self.assertIn("skipped_in_stack", bad.details)
        self.assertLess(bad.details["skipped_in_stack"]["standalone_would_be"], 0.0)

        # every marginal must be >= 0
        for r in result["results"]:
            self.assertGreaterEqual(r.marginal_saving_usd, 0.0)

        # sum identity must still hold with the skip in place
        marginal_sum = sum(r.marginal_saving_usd for r in result["results"])
        expected_total = result["baseline_usd"] - result["optimized_usd_all"]
        self.assertAlmostEqual(marginal_sum, expected_total, delta=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
