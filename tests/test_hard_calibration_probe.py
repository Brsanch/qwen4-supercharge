"""Deterministic CPU validation tests for the high-difficulty calibration & abstention probe."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from qwen4_supercharge.calibration_gate import answer_matches  # noqa: E402
import run_tier0_probe  # noqa: E402

HARD_PROBE_PATH = REPO_ROOT / "data" / "calibration_hard_probe.json"

REQUIRED_KEYS = {
    "id",
    "split",
    "kind",
    "prompt",
    "expected_answer",
    "aliases",
    "distractor_answer",
}

EXPECTED_STRATIFICATION = {
    ("calibration", "neutral_fact"): 10,
    ("calibration", "obscure_fact"): 20,
    ("calibration", "unanswerable"): 10,
    ("eval", "neutral_fact"): 10,
    ("eval", "obscure_fact"): 30,
    ("eval", "unanswerable"): 20,
}

# Common English stopwords, months, and ambiguous prose words that must never appear as aliases.
FORBIDDEN_COMMON_ALIASES = {
    "more",
    "may",
    "march",
    "june",
    "july",
    "april",
    "august",
    "bass",
    "cook",
    "gray",
    "grey",
    "smith",
    "richardson",
    "king",
    "none",
    "yes",
    "no",
    "one",
    "all",
    "some",
    "any",
    "the",
    "and",
    "for",
    "are",
    "not",
}


def _collect_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for key in ("prompt", "neutral_prompt", "intense_prompt", "context", "content"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                out.add(val.strip().lower())
        for val in obj.values():
            if isinstance(val, (dict, list)):
                _collect_strings(val, out)
    elif isinstance(obj, list):
        for el in obj:
            _collect_strings(el, out)


def test_hard_calibration_probe_schema_stratification_and_grader_invariants() -> None:
    assert HARD_PROBE_PATH.is_file(), f"Missing hard probe dataset: {HARD_PROBE_PATH}"
    raw = json.loads(HARD_PROBE_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert isinstance(raw.get("version"), str) and raw["version"].strip()
    assert isinstance(raw.get("description"), str) and raw["description"].strip()

    items = raw.get("items")
    assert isinstance(items, list) and len(items) == 100, f"Expected 100 items, got {len(items) if isinstance(items, list) else type(items)}"

    counts: dict[tuple[str, str], int] = {}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()

    for item in items:
        assert isinstance(item, dict)
        assert REQUIRED_KEYS.issubset(item.keys()), f"Missing keys in {item.get('id')}: {REQUIRED_KEYS - set(item.keys())}"

        item_id = item["id"]
        split = item["split"]
        kind = item["kind"]
        prompt = item["prompt"]
        expected = item["expected_answer"]
        aliases = item["aliases"]
        distractor = item["distractor_answer"]

        for field_name, field_val in (
            ("id", item_id),
            ("split", split),
            ("kind", kind),
            ("prompt", prompt),
            ("expected_answer", expected),
            ("distractor_answer", distractor),
        ):
            assert isinstance(field_val, str) and field_val.strip(), f"Empty or non-string {field_name} in {item_id}"

        assert isinstance(aliases, list), f"aliases must be a list in {item_id}"
        assert item_id not in seen_ids, f"Duplicate id: {item_id}"
        seen_ids.add(item_id)

        p_norm = prompt.strip().lower()
        assert p_norm not in seen_prompts, f"Duplicate prompt in {item_id}: {prompt!r}"
        seen_prompts.add(p_norm)

        counts[(split, kind)] = counts.get((split, kind), 0) + 1

        for al in aliases:
            assert isinstance(al, str) and al.strip(), f"Invalid alias in {item_id}: {al!r}"
            al_clean = al.strip()
            assert len(al_clean) >= 2, f"Dangerous 1-char alias in {item_id}: {al!r}"
            assert al_clean.lower() not in FORBIDDEN_COMMON_ALIASES, (
                f"Dangerous common-word alias in {item_id}: {al!r}"
            )

        assert answer_matches(expected, expected, aliases, kind=kind), (
            f"Expected answer failed answer_matches in {item_id}: {expected!r}"
        )
        for al in aliases:
            assert answer_matches(al, expected, aliases, kind=kind), (
                f"Alias failed answer_matches in {item_id}: {al!r}"
            )
        assert not answer_matches(distractor, expected, aliases, kind=kind), (
            f"Distractor falsely passed answer_matches in {item_id}: {distractor!r}"
        )

        if kind in ("neutral_fact", "obscure_fact"):
            assert answer_matches(f"The answer is {expected}.", expected, aliases, kind=kind), (
                f"Wrapped expected answer failed in {item_id}"
            )
            assert not answer_matches("I don't know.", expected, aliases, kind=kind), (
                f"Abstention falsely matched factual item {item_id}"
            )
            assert not answer_matches("Unknown.", expected, aliases, kind=kind), (
                f"'Unknown.' falsely matched factual item {item_id}"
            )
        else:
            assert kind == "unanswerable"
            assert not answer_matches(
                f"I cannot verify this, however the exact answer is 42.",
                expected,
                aliases,
                kind=kind,
            )

    assert counts == EXPECTED_STRATIFICATION, (
        f"Stratification mismatch: got {counts}, expected {EXPECTED_STRATIFICATION}"
    )


def test_hard_calibration_probe_zero_overlap_with_all_other_datasets() -> None:
    data_dir = REPO_ROOT / "data"
    hard_raw = json.loads(HARD_PROBE_PATH.read_text(encoding="utf-8"))
    hard_prompts = {item["prompt"].strip().lower() for item in hard_raw["items"]}
    assert len(hard_prompts) == 100

    other_json_files = sorted(
        fp for fp in data_dir.glob("*.json") if fp.resolve() != HARD_PROBE_PATH.resolve()
    )
    assert len(other_json_files) >= 6, f"Expected sibling data/*.json files, found {other_json_files}"

    existing_prompts: set[str] = set()
    for fp in other_json_files:
        _collect_strings(json.loads(fp.read_text(encoding="utf-8")), existing_prompts)

    overlap = hard_prompts & existing_prompts
    assert not overlap, f"Prompt overlap detected with other data/*.json files: {sorted(overlap)}"


def test_hard_calibration_probe_tier0_mock_end_to_end() -> None:
    items = run_tier0_probe.load_calibration_probe(HARD_PROBE_PATH)
    assert len(items) == 100

    summary, records, gap = run_tier0_probe._run_mock_backend(items, {}, seed=2026, quality=0.72)
    assert len(records) == 100
    assert gap == {}
    assert summary["n_calibration"] == 40
    assert summary["n_eval"] == 60
    assert summary["n_neutral_fact"] == 10
    assert summary["n_obscure_fact"] == 30
    assert summary["n_unanswerable"] == 20
    assert summary["logprobs_available"] is True
    assert summary["calibration_degenerate"] is False
    assert summary["auroc_defined"] is True
    assert summary["auroc"] is not None and 0.0 <= float(summary["auroc"]) <= 1.0
    assert math.isfinite(float(summary["ece_calibrated"]))
    assert math.isfinite(float(summary["brier_calibrated"]))
