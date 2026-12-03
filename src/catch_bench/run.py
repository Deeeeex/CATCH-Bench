"""Run user code at distinct trajectory, probe and executor stages."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from pathlib import Path

from . import baselines as base
from .acon import ACON, templates
from .contract import messages, normalize_probe
from .external import (
    BM25,
    BGE,
    LINGUA,
    bm25_artifact,
    bge_m3_artifact,
    llmlingua2_artifact,
    dense_encoder,
    lingua_compressor,
)
from .summary import SUMMARY_ROUTES, summarize
from .io import keyed
from . import persistent
from .planning import SINGLE, MULTIHOP, INDEX_MULTIHOP, generated_readout

WINDOW = "sliding_window_16k"
LEXICAL = "lexical_single_shot"
INDEX = "event_index_lexical"

TRACKS = {
    **dict.fromkeys(SUMMARY_ROUTES, "pre"),
    BM25: "post",
    BGE: "post",
    LINGUA: "pre",
    WINDOW: "pre",
    LEXICAL: "post",
    persistent.MEM0: "hybrid",
    INDEX: "hybrid",
    INDEX_MULTIHOP: "hybrid",
    SINGLE: "post",
    MULTIHOP: "post",
}

GENERATED = (SINGLE, MULTIHOP, INDEX_MULTIHOP)


def load_callable(spec):
    """Import package.module:function or /path/to/file.py:function."""
    source, sep, name = spec.rpartition(":")
    if not sep or not name:
        raise ValueError(f"Use module:function or file.py:function, got {spec!r}")
    if source.endswith(".py"):
        path = Path(source).resolve(strict=True)
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(source)
    function = getattr(module, name)
    if not callable(function):
        raise ValueError(f"{spec} is not callable")
    return function


def _trajectory(row):
    events = []
    seen = set()
    last = -1
    for raw in row["events"]:
        event = {
            key: raw[key] for key in ("content", "event_id", "role", "sequence_index")
        }
        if (
            not all(isinstance(event[k], str) for k in ("content", "event_id", "role"))
            or event["event_id"] in seen
            or event["sequence_index"] <= last
        ):
            raise ValueError(
                "Expected unique event identifiers and increasing sequence positions"
            )
        seen.add(event["event_id"])
        last = event["sequence_index"]
        events.append(event)
    if not events:
        raise ValueError("Trajectory contains no events")
    return {
        "events": events,
        "checkpoint_event_ids": row.get("checkpoint_event_ids", []),
    }


def _bounded(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty context artifact")
    if base.count_tokens(text) > base.ACTIVE_CONTEXT_BUDGET:
        raise ValueError("Readout exceeds the 16,384-token budget")
    return text


def _failure(key, stage, error):
    return {
        "case_id": key,
        "status": stage + "_error",
        "error_type": type(error).__name__,
        "detail": str(error)[:300],
    }


def commit(trajectories, policy, track=None, compressor=None):
    """Commit every variant, with no probe/scoring input argument."""
    if (policy in SUMMARY_ROUTES) != bool(compressor):
        raise ValueError("Provide --compressor exactly for checkpoint summary routes")
    compress = load_callable(compressor) if compressor else None
    # Fail fast on missing optional packages or model paths before evaluating a split.
    if policy == persistent.MEM0:
        persistent.check_config()
    if policy == ACON:
        templates()
    if policy == LINGUA:
        lingua_compressor()
    custom = None
    if policy in TRACKS:
        if track and track != TRACKS[policy]:
            raise ValueError(f"{policy} uses the {TRACKS[policy]} envelope")
        track = TRACKS[policy]
    else:
        if track not in ("pre", "post", "hybrid"):
            raise ValueError("A custom policy requires --track pre, post or hybrid")
        custom = load_callable(policy)
    for key, row in keyed(trajectories):
        trajectory = _trajectory(row)
        events = trajectory["events"]
        try:
            if custom:
                store = custom(trajectory)
            elif policy == persistent.MEM0:
                store = persistent.ingest(key, trajectory)
            elif policy in SUMMARY_ROUTES:
                store = summarize(trajectory, policy, compress)
            elif policy == LINGUA:
                store = llmlingua2_artifact(
                    events=events, compressor=lingua_compressor()
                )
            elif policy == WINDOW:
                store = base.render_events(
                    base.suffix_within_budget(events, base.ACTIVE_CONTEXT_BUDGET)
                )
            elif policy in (INDEX, INDEX_MULTIHOP):
                index = base.build_event_index(events)
                store = {
                    "index_text": index.text,
                    "terms": index.terms_by_event_id,
                    # The multi-hop protocol permits raw lexical previews for earlier queries.
                    "events": events
                    if policy == INDEX_MULTIHOP
                    else [
                        e for e in events if e["event_id"] in index.terms_by_event_id
                    ],
                }
            else:
                store = events
            if track == "pre":
                _bounded(store)
            json.dumps(store, allow_nan=False)
            yield {
                "case_id": key,
                "route": policy,
                "track": track,
                "status": "ok",
                "store": store,
            }
        except Exception as error:
            yield _failure(key, "commit", error)


def requests(commits, probes_path, readout=None, planner=None):
    """Read probes only after commits have been materialized."""
    probes = {key: normalize_probe(row) for key, row in keyed(probes_path)}
    reader = load_callable(readout) if readout else None
    plan = load_callable(planner) if planner else None
    for key, saved in keyed(commits):
        if key not in probes:
            raise ValueError(f"Commit has no matching probe: {key}")
        probe = probes.pop(key)
        if saved["status"] != "ok":
            yield saved
            continue
        route, track, store = saved["route"], saved["track"], saved["store"]
        if track not in ("pre", "post", "hybrid"):
            raise ValueError(f"Unknown track: {track}")
        if (route in GENERATED) != bool(plan):
            raise ValueError("Provide --planner exactly for generated-query routes")
        if reader and (track == "pre" or route in TRACKS):
            raise ValueError("A custom readout requires a custom post or hybrid policy")
        if not reader and track != "pre" and route not in TRACKS:
            raise ValueError(f"{route} needs --readout module:function")
        if route == BGE:
            dense_encoder()
        if route == BM25:
            import rank_bm25  # noqa: F401
        try:
            queries = []
            if track == "pre":
                artifact = store
            elif reader:
                public_probe = {
                    k: probe[k] for k in ("question", "action_choices", "state_legend")
                }
                public_probe["state_schema"] = (
                    probe.get("state_schema")
                    or probe["output_contract"]["state_schema"]
                )
                artifact = reader(store, public_probe)
            elif route in GENERATED:
                artifact, queries = generated_readout(route, store, probe, plan)
            elif route == persistent.MEM0:
                artifact = persistent.readout(key, store, probe["question"])
            elif route == BM25:
                artifact = bm25_artifact(query=probe["question"], events=store)
            elif route == BGE:
                artifact = bge_m3_artifact(
                    query=probe["question"], events=store, model=dense_encoder()
                )
            elif route == LEXICAL:
                selected = base.lexical_select(
                    probe["question"], store, token_budget=base.ACTIVE_CONTEXT_BUDGET
                )
                artifact = base.render_events(selected)
            else:
                index = base.EventIndex("", store["terms"])
                selected = base.event_index_select(
                    probe["question"],
                    index,
                    store["events"],
                    token_budget=base.ACTIVE_CONTEXT_BUDGET,
                )
                artifact = base.render_events(selected)
            _bounded(artifact)
            digest = hashlib.sha256(
                json.dumps(artifact, ensure_ascii=False).encode()
            ).hexdigest()
            # Keep the frozen route ID for built-ins and a portable display name for plugins.
            label = route.rsplit("/", 1)[-1]
            yield {
                "case_id": key,
                "status": "ok",
                "artifact_sha256": digest,
                "artifact_tokens": base.count_tokens(artifact),
                "retrieval_queries": queries,
                "messages": messages(label, artifact, probe),
            }
        except Exception as error:
            yield _failure(key, "readout", error)
    if probes:
        raise ValueError(f"{len(probes)} probe(s) have no corresponding commit")


def answer(requests_path, executor):
    execute = load_callable(executor)
    for key, row in keyed(requests_path):
        if row["status"] != "ok":
            yield {
                k: v
                for k, v in row.items()
                if k in ("case_id", "status", "error_type", "detail")
            }
            continue
        try:
            output = execute(row["messages"])
            json.dumps(output, allow_nan=False)
            yield {"case_id": key, "output": output}
        except Exception as error:
            yield _failure(key, "executor", error)
