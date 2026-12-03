"""The deterministic window, lexical retrieval and indexed lexical paper baselines."""

from __future__ import annotations


import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable

import tiktoken


ACTIVE_CONTEXT_BUDGET = 16_384
_TERM = re.compile(r"[^\W_]+", flags=re.UNICODE)


class HeldoutExecutionError(ValueError):
    """Raised when an artifact exceeds the protocol budget."""


@dataclass(frozen=True, slots=True)
class EventIndex:
    text: str
    terms_by_event_id: dict[str, tuple[str, ...]]


@lru_cache(maxsize=1)
def encoding():
    return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(encoding().encode(text, disallowed_special=()))


def render_events(events: Iterable[dict[str, Any]]) -> str:
    return "\n\n".join(_render_event(event) for event in events)


def _render_event(event: dict[str, Any]) -> str:
    return (
        f"[event={event['event_id']} role={event['role']} "
        f"sequence={event['sequence_index']}]\n{event['content']}"
    )


def _terms(text: str) -> tuple[str, ...]:
    return tuple(term.casefold() for term in _TERM.findall(text))


def suffix_within_budget(
    events: list[dict[str, Any]],
    token_budget: int,
) -> tuple[dict[str, Any], ...]:
    selected: list[dict[str, Any]] = []
    used = 0
    separator_cost = count_tokens("\n\n")
    for event in reversed(events):
        event_cost = count_tokens(_render_event(event))
        added = event_cost + (separator_cost if selected else 0)
        if used + added > token_budget:
            break
        selected.insert(0, event)
        used += added
    while selected and count_tokens(render_events(selected)) > token_budget:
        selected.pop(0)
    return tuple(selected)


def _select_ranked_events(
    ranked: Iterable[dict[str, Any]],
    token_budget: int,
) -> tuple[dict[str, Any], ...]:
    selected: list[dict[str, Any]] = []
    used = 0
    separator_cost = count_tokens("\n\n")
    for event in ranked:
        event_cost = count_tokens(_render_event(event))
        added = event_cost + (separator_cost if selected else 0)
        if used + added <= token_budget:
            selected.append(event)
            used += added
    return tuple(selected)


def lexical_select(
    query: str,
    events: list[dict[str, Any]],
    *,
    token_budget: int,
) -> tuple[dict[str, Any], ...]:
    query_terms = set(_terms(query))
    document_terms = [set(_terms(event["content"])) for event in events]
    frequency = {
        term: sum(term in terms for terms in document_terms) for term in query_terms
    }
    ranked = sorted(
        (
            (
                sum(
                    math.log((len(events) + 1) / (frequency[term] + 0.5))
                    for term in query_terms.intersection(terms)
                ),
                event["sequence_index"],
                event,
            )
            for event, terms in zip(events, document_terms, strict=True)
        ),
        key=lambda row: (row[0], row[1]),
        reverse=True,
    )
    selected = list(
        _select_ranked_events(
            (event for _, _, event in ranked),
            token_budget,
        )
    )
    selected.sort(key=lambda event: event["sequence_index"])
    while selected and count_tokens(render_events(selected)) > token_budget:
        selected.pop()
    return tuple(selected)


def build_event_index(events: list[dict[str, Any]]) -> EventIndex:
    terms_by_event = {
        event["event_id"]: tuple(dict.fromkeys(_terms(event["content"])))
        for event in events
    }
    frequency = Counter(
        term for terms in terms_by_event.values() for term in set(terms)
    )
    rows = []
    selected_terms: dict[str, tuple[str, ...]] = {}
    for event in events:
        terms = terms_by_event[event["event_id"]]
        rare = tuple(
            sorted(
                terms,
                key=lambda term: (
                    frequency[term],
                    terms.index(term),
                    term,
                ),
            )[:8]
        )
        selected_terms[event["event_id"]] = rare
        rows.append(
            f"{event['event_id']}\tseq={event['sequence_index']}\t"
            f"role={event['role']}\tterms={' '.join(rare)}"
        )
    while rows and count_tokens("\n".join(rows)) > ACTIVE_CONTEXT_BUDGET:
        rows.pop()
    retained_ids = {row.split("\t", 1)[0] for row in rows}
    retained_terms = {
        event_id: terms
        for event_id, terms in selected_terms.items()
        if event_id in retained_ids
    }
    text = "\n".join(rows)
    _require_budget(text, ACTIVE_CONTEXT_BUDGET, "event_index")
    return EventIndex(text=text, terms_by_event_id=retained_terms)


def event_index_select(
    query: str,
    index: EventIndex,
    events: list[dict[str, Any]],
    *,
    token_budget: int,
) -> tuple[dict[str, Any], ...]:
    query_terms = set(_terms(query))
    event_by_id = {event["event_id"]: event for event in events}
    ranked_ids = sorted(
        index.terms_by_event_id,
        key=lambda event_id: (
            len(query_terms.intersection(index.terms_by_event_id[event_id])),
            event_by_id[event_id]["sequence_index"],
        ),
        reverse=True,
    )
    selected = list(
        _select_ranked_events(
            (event_by_id[event_id] for event_id in ranked_ids),
            token_budget,
        )
    )
    selected.sort(key=lambda event: event["sequence_index"])
    while selected and count_tokens(render_events(selected)) > token_budget:
        selected.pop()
    return tuple(selected)


def _require_budget(text: str, budget: int, label: str) -> None:
    observed = count_tokens(text)
    if observed > budget:
        raise HeldoutExecutionError(
            f"artifact budget exceeded: {label}:{observed}/{budget}"
        )
