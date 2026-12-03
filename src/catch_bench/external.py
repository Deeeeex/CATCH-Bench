"""Paper adapters for BM25, BGE-M3 and LLMLingua-2."""

from __future__ import annotations
import re
from functools import lru_cache
from os import environ
from typing import Any, Iterable, Sequence
from .baselines import ACTIVE_CONTEXT_BUDGET, count_tokens, render_events, encoding

BM25 = "rank_bm25_okapi"
BGE = "bge_m3_dense"
LINGUA = "llmlingua2_task_agnostic"
_TERM = re.compile(r"[A-Za-z0-9_]+")


def lexical_terms(text: str) -> list[str]:
    """Frozen preprocessing used for both BM25 documents and queries."""

    return _TERM.findall(text.lower())


def _ranked_artifact(
    *,
    events: Sequence[dict[str, Any]],
    scores: Iterable[float],
    token_budget: int,
) -> str:
    ranked = sorted(
        zip(scores, events, strict=True),
        key=lambda row: (float(row[0]), int(row[1]["sequence_index"])),
        reverse=True,
    )
    selected: list[dict[str, Any]] = []
    for score, event in ranked:
        candidate = sorted(
            (*selected, event),
            key=lambda item: int(item["sequence_index"]),
        )
        rendered = render_events(candidate)
        if count_tokens(rendered) <= token_budget:
            selected.append(event)
    selected.sort(key=lambda item: int(item["sequence_index"]))
    artifact = render_events(selected)
    if not artifact or count_tokens(artifact) > token_budget:
        raise ValueError("retrieval produced an empty or over-budget artifact")
    return artifact


def bm25_artifact(
    *,
    query: str,
    events: Sequence[dict[str, Any]],
    token_budget: int = ACTIVE_CONTEXT_BUDGET,
) -> str:
    """Retrieve events with the official ``rank_bm25.BM25Okapi`` package."""

    from rank_bm25 import BM25Okapi

    corpus = [lexical_terms(str(event["content"])) for event in events]
    index = BM25Okapi(corpus)
    scores = index.get_scores(lexical_terms(query))
    return _ranked_artifact(
        events=events,
        scores=scores,
        token_budget=token_budget,
    )


def bge_m3_artifact(
    *,
    query: str,
    events: Sequence[dict[str, Any]],
    model,
    batch_size: int = 4,
    token_budget: int = ACTIVE_CONTEXT_BUDGET,
) -> str:
    """Retrieve events with BGE-M3 dense embeddings from FlagEmbedding."""

    import numpy as np

    documents = [str(event["content"]) for event in events]
    query_output = model.encode(
        [query],
        batch_size=1,
        max_length=8192,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    document_output = model.encode(
        documents,
        batch_size=batch_size,
        max_length=8192,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    query_vector = np.asarray(query_output["dense_vecs"], dtype=np.float32)[0]
    document_vectors = np.asarray(document_output["dense_vecs"], dtype=np.float32)
    scores = document_vectors @ query_vector
    return _ranked_artifact(
        events=events,
        scores=scores,
        token_budget=token_budget,
    )


def llmlingua2_artifact(
    *,
    events: Sequence[dict[str, Any]],
    compressor: Any,
    target_tokens: int = 15_000,
    token_budget: int = ACTIVE_CONTEXT_BUDGET,
) -> str:
    """Compress the whole pre-probe trajectory with official LLMLingua-2."""

    source = render_events(events)
    result = compressor.compress_prompt(
        [source],
        instruction="",
        question="",
        target_token=target_tokens,
        use_context_level_filter=False,
        use_token_level_filter=True,
        force_tokens=["\n"],
        force_reserve_digit=False,
    )
    artifact = str(result["compressed_prompt"]).strip()
    pre_clip_tokens = count_tokens(artifact)
    if pre_clip_tokens > token_budget:
        token_ids = encoding().encode(artifact, disallowed_special=())
        artifact = (
            encoding()
            .decode_bytes(token_ids[:token_budget])
            .decode("utf-8", errors="ignore")
            .strip()
        )
    observed_tokens = count_tokens(artifact)
    if not artifact or observed_tokens > token_budget:
        raise ValueError(
            f"LLMLingua-2 artifact violates budget after clipping: "
            f"{observed_tokens}/{token_budget}"
        )
    return artifact


@lru_cache(maxsize=1)
def dense_encoder():
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel(
        environ["CATCH_BGE_PATH"],
        use_fp16=False,
        devices=environ.get("CATCH_DEVICE", "cpu"),
    )


@lru_cache(maxsize=1)
def lingua_compressor():
    from llmlingua import PromptCompressor

    return PromptCompressor(
        model_name=environ["CATCH_LINGUA_PATH"],
        device_map=environ.get("CATCH_DEVICE", "cpu"),
        use_llmlingua2=True,
    )
