"""Pair-level CATCH scores with the full reference denominator."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from typing import Any

from .contract import contract_from_probe, normalize_probe, parse_state_action_output
from .io import keyed


def score(probes_path, gold_path, predictions_path):
    probes = {key: normalize_probe(row) for key, row in keyed(probes_path)}
    gold = dict(keyed(gold_path))
    if not gold or probes.keys() != gold.keys():
        raise ValueError(
            "Probes and scoring references must contain the same nonempty case IDs"
        )
    predictions = dict(keyed(predictions_path))
    unknown = predictions.keys() - gold.keys()
    if unknown:
        raise ValueError(f"Unrecognized prediction case_id: {min(unknown)}")

    variants = []
    pair_gold = {}
    for key, reference in gold.items():
        probe = probes[key]
        contract = contract_from_probe(probe)
        state = reference.get("expected_state", reference.get("assignment"))
        if isinstance(state, str):
            state = json.loads(state)
        expected_action = reference["expected_action"]
        if (
            not isinstance(state, dict)
            or state.keys() != contract.state_schema.keys()
            or any(
                value not in contract.state_schema[field]
                for field, value in state.items()
            )
            or expected_action not in contract.action_choices
        ):
            raise ValueError(f"Scoring reference does not match probe for {key}")

        entry = predictions.get(key, {})
        status = entry.get("status", "ok") if key in predictions else "missing"
        if not isinstance(status, str) or not status:
            raise ValueError(f"Invalid status for {key}")
        output = {}
        if status == "ok":
            raw = entry.get("output")
            try:
                text = raw if isinstance(raw, str) else json.dumps(raw)
                output = parse_state_action_output(text, probe=probe)
            except (TypeError, ValueError):
                status = "invalid"
        structural = status == "ok"
        state_correct = structural and output["state"] == state
        action_correct = (
            structural
            and output["decision"] == "act"
            and output["action"] == expected_action
        )
        variants.append(
            {
                "case_id": key,
                "pair_id": reference["pair_id"],
                "variant_id": reference["variant_id"],
                "cluster_id": reference["cluster_id"],
                "family": reference["family"],
                "horizon_tokens": reference["horizon_tokens"],
                "evidence_set_arity": reference["evidence_set_arity"],
                "action": output.get("action"),
                "state": output.get("state"),
                "decision": output.get("decision"),
                "status": status,
                "structurally_valid": structural,
                "abstained": structural and output["decision"] == "abstain",
                "state_correct": state_correct,
                "action_correct": action_correct,
                "state_to_action_mapping_error": state_correct and not action_correct,
                "correct": state_correct and action_correct,
            }
        )
        metadata = {
            k: reference[k]
            for k in ("cluster_id", "family", "horizon_tokens", "evidence_set_arity")
        }
        if pair_gold.setdefault(reference["pair_id"], metadata) != metadata:
            raise ValueError(f"Inconsistent pair metadata for {reference['pair_id']}")

    pairs = _pair_rows(variants, pair_gold)
    return {
        "metrics": _metrics(variants, pairs),
        "bootstrap_cluster_count": len({row["cluster_id"] for row in pairs}),
        "cluster_bootstrap_95_percentile": _cluster_bootstrap(pairs),
        "status_counts": dict(Counter(row["status"] for row in variants)),
        "failures_remain_in_denominator": True,
        "pair_rows": pairs,
        "variant_rows": variants,
    }


BOOTSTRAP_SEED = 20_260_723
BOOTSTRAP_RESAMPLES = 10_000


def _pair_rows(
    variants: list[dict[str, Any]], pair_gold: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in variants:
        grouped[row["pair_id"]].append(row)
    if set(grouped) != set(pair_gold):
        raise ValueError("pair coverage drift")
    rows = []
    for pair_id, items in sorted(grouped.items()):
        if len(items) != 2 or {row["variant_id"] for row in items} != {
            "variant_1",
            "variant_2",
        }:
            raise ValueError(f"counterfactual pair incomplete: {pair_id}")
        rows.append(
            {
                "action_pair_success": all(row["action_correct"] for row in items),
                "cluster_id": pair_gold[pair_id]["cluster_id"],
                "counterfactual_action_flip": len({row["action"] for row in items}) == 2
                and all(row["action"] is not None for row in items),
                "evidence_set_arity": pair_gold[pair_id]["evidence_set_arity"],
                "family": pair_gold[pair_id]["family"],
                "horizon_tokens": pair_gold[pair_id]["horizon_tokens"],
                "pair_id": pair_id,
                "pair_success": all(row["correct"] for row in items),
                "state_pair_success": all(row["state_correct"] for row in items),
                "structurally_valid_pair": all(
                    row["structurally_valid"] for row in items
                ),
            }
        )
    return rows


def _metrics(
    variants: list[dict[str, Any]], pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "abstention_rate": sum(row["abstained"] for row in variants) / len(variants),
        "action_pair_success_count": sum(row["action_pair_success"] for row in pairs),
        "action_pair_success_rate": sum(row["action_pair_success"] for row in pairs)
        / len(pairs),
        "action_variant_accuracy": sum(row["action_correct"] for row in variants)
        / len(variants),
        "counterfactual_action_flip_rate": sum(
            row["counterfactual_action_flip"] for row in pairs
        )
        / len(pairs),
        "pair_count": len(pairs),
        "pair_success_count": sum(row["pair_success"] for row in pairs),
        "pair_success_rate": sum(row["pair_success"] for row in pairs) / len(pairs),
        "state_pair_success_count": sum(row["state_pair_success"] for row in pairs),
        "state_pair_success_rate": sum(row["state_pair_success"] for row in pairs)
        / len(pairs),
        "state_to_action_mapping_error_count": sum(
            row["state_to_action_mapping_error"] for row in variants
        ),
        "state_variant_accuracy": sum(row["state_correct"] for row in variants)
        / len(variants),
        "structural_validity_rate": sum(row["structurally_valid"] for row in variants)
        / len(variants),
        "variant_count": len(variants),
        "variant_accuracy": sum(row["correct"] for row in variants) / len(variants),
    }


def _cluster_bootstrap(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    by_cluster: dict[str, list[bool]] = defaultdict(list)
    for row in pairs:
        by_cluster[row["cluster_id"]].append(row["pair_success"])
    clusters = sorted(by_cluster)
    if not clusters:
        raise ValueError("no bootstrap clusters")
    randomizer = random.Random(BOOTSTRAP_SEED)
    values = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sampled = [randomizer.choice(clusters) for _ in clusters]
        outcomes = [outcome for cluster in sampled for outcome in by_cluster[cluster]]
        values.append(sum(outcomes) / len(outcomes))
    values.sort()
    return {
        "lower": _percentile(values, 0.025),
        "point": sum(row["pair_success"] for row in pairs) / len(pairs),
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "upper": _percentile(values, 0.975),
    }


def _percentile(values: list[float], probability: float) -> float:
    index = max(0, min(len(values) - 1, round(probability * (len(values) - 1))))
    return values[index]
