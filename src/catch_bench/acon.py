"""CATCH checkpoint adapter for the pinned Microsoft ACON history templates."""

from __future__ import annotations
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Literal
import os

ACON = "acon_terra_rolling"

ACON_PINNED_COMMIT = "d63f9ae18959dc7215ff62899c94c5e8c56847ae"
ACON_SYSTEM_RELATIVE = "experiments/appworld/prompts/context_opt/system_prompt.jinja"
ACON_HISTORY_RELATIVE = (
    "experiments/appworld/prompts/context_opt/prompt_history_v2.jinja"
)
ACON_CONFIG_RELATIVE = (
    "experiments/appworld/configs/context_opt/gpt-4.1-mini_history.yaml"
)
ACON_EXPECTED_HASHES = {
    ACON_SYSTEM_RELATIVE: (
        "f9a0a5188d643d0990a422e94557e781e9e4f9c00a6506f699c4956b7096a392"
    ),
    ACON_HISTORY_RELATIVE: (
        "0508caa837c50403be2c8545646359a0fb72009fb14df3a8acf85aedaf649834"
    ),
    ACON_CONFIG_RELATIVE: (
        "5d1b48c4f824e9a197811cf230845f3f481df3c96491d6953ed8de5447fae84c"
    ),
}
ACON_TASK_BRIDGE = (
    "Maintain a resumable context for this ongoing agent trajectory. "
    "The future continuation request is not yet known."
)
ACON_SYNTHETIC_ASSISTANT = (
    "[CATCH role bridge: no assistant action was recorded before this "
    "public observation.]"
)
ACON_SYNTHETIC_USER = (
    "[CATCH role bridge: no public observation was recorded before the next "
    "assistant event or checkpoint.]"
)


@lru_cache(maxsize=1)
def templates():
    from jinja2 import Environment, StrictUndefined

    root = Path(os.environ["CATCH_ACON_PATH"])
    for name, expected in ACON_EXPECTED_HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"ACON template/config hash mismatch: {name}")
    environment = Environment(
        undefined=StrictUndefined, autoescape=False, keep_trailing_newline=True
    )
    history = environment.from_string(
        (root / ACON_HISTORY_RELATIVE).read_text(encoding="utf-8")
    )
    return (root / ACON_SYSTEM_RELATIVE).read_text(encoding="utf-8"), history


def update_acon(prior, chunk, compressor):
    system, template = templates()
    prior_summary, prior_messages = prior
    all_messages = _alternate_acon_messages(
        [*prior_messages, *_events_to_acon_messages(chunk)]
    )
    start, preserved = _partition_acon_recent_turn(all_messages)
    history = all_messages[:start]
    _validate_acon_partition(all_messages, history, preserved)
    previous = (
        f"<PREVIOUS_SUMMARY>\n{prior_summary}\n</PREVIOUS_SUMMARY>"
        if prior_summary
        else ""
    )
    user = template.render(
        task=ACON_TASK_BRIDGE,
        prev_summary=previous,
        history=_acon_history_text(history),
    )
    raw = compressor(
        [{"role": "system", "content": system}, {"role": "user", "content": user}]
    ).strip()
    summary = raw.split("# History Summary", 1)[-1].strip()
    if not summary:
        raise ValueError("Empty ACON history summary")
    artifact = (
        f"<HISTORY_SUMMARY>\n{summary}\n</HISTORY_SUMMARY>\n\n"
        f"<PRESERVED_RECENT_TURNS>\n{_acon_history_text(preserved)}\n</PRESERVED_RECENT_TURNS>"
    )
    return artifact, (summary, preserved)


def _events_to_acon_messages(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map public roles to ACON roles without merging public event content.

    ACON sessions alternate assistant actions and user observations. CATCH
    roles other than assistant are observations. Alternation is established
    only after prior preserved messages and the new prefix are joined.
    """

    messages = []
    for event in events:
        role: Literal["assistant", "user"] = (
            "assistant" if event["role"] == "assistant" else "user"
        )
        messages.append(
            {
                "role": role,
                "content": event["content"],
                "event_ids": [event["event_id"]],
            }
        )
    return messages


def _alternate_acon_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Insert explicit empty-side markers so arbitrary streams form turns.

    The markers carry no source event IDs and therefore cannot be mistaken for
    trajectory evidence. They make consecutive assistant events or consecutive
    observations representable under ACON's assistant-user turn assumption
    without merging, dropping, or inventing public event content.
    """

    output: list[dict[str, Any]] = []
    for message in messages:
        _validate_acon_message(message)
        if not output and message["role"] == "user":
            output.append(_synthetic_acon_message("assistant"))
        elif output and output[-1]["role"] == message["role"]:
            opposite: Literal["assistant", "user"] = (
                "user" if message["role"] == "assistant" else "assistant"
            )
            output.append(_synthetic_acon_message(opposite))
        output.append(
            {
                "role": message["role"],
                "content": message["content"],
                "event_ids": list(message["event_ids"]),
            }
        )
    return output


def _synthetic_acon_message(
    role: Literal["assistant", "user"],
) -> dict[str, Any]:
    return {
        "role": role,
        "content": (
            ACON_SYNTHETIC_ASSISTANT if role == "assistant" else ACON_SYNTHETIC_USER
        ),
        "event_ids": [],
    }


def _partition_acon_recent_turn(
    messages: list[dict[str, Any]],
) -> tuple[int, list[dict[str, Any]]]:
    """Preserve ACON's last completed turn plus any unmatched suffix.

    Official ACON is called after an observation, so the most recent message is
    normally the user half of an assistant-user turn. CATCH checkpoints may
    instead end on one or more assistant events. Keeping the entire suffix from
    the last turn's assistant prevents those unmatched events from disappearing
    at the adapter boundary while retaining ACON's one-completed-turn policy.
    """

    if not messages:
        return 0, []
    user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if messages[index]["role"] == "user"
        ),
        None,
    )
    if user_index is None:
        return len(messages), []
    assistant_index = next(
        (
            index
            for index in range(user_index - 1, -1, -1)
            if messages[index]["role"] == "assistant"
        ),
        None,
    )
    start = user_index if assistant_index is None else assistant_index
    preserved = messages[start:]
    return start, preserved


def _validate_acon_partition(
    messages: list[dict[str, Any]],
    history: list[dict[str, Any]],
    preserved: list[dict[str, Any]],
) -> None:
    """Require every mapped public event to enter exactly one output lane."""

    def event_ids(items: Iterable[dict[str, Any]]) -> list[str]:
        return [event_id for item in items for event_id in item["event_ids"]]

    source = event_ids(messages)
    partitioned = event_ids([*history, *preserved])
    if source != partitioned or len(source) != len(set(source)):
        raise ValueError("ACON event partition mismatch")


def _acon_history_text(messages: Iterable[dict[str, Any]]) -> str:
    blocks = []
    for message in messages:
        _validate_acon_message(message)
        label = "ASSISTANT" if message["role"] == "assistant" else "USER"
        blocks.append(f"{label}:\n{message['content']}")
    return "\n\n".join(blocks).strip()


def _validate_acon_message(message: dict[str, Any]) -> None:
    if (
        not isinstance(message, dict)
        or set(message) != {"role", "content", "event_ids"}
        or message.get("role") not in {"assistant", "user"}
        or not isinstance(message.get("content"), str)
        or not isinstance(message.get("event_ids"), list)
        or any(not isinstance(event_id, str) for event_id in message["event_ids"])
        or (
            not message["event_ids"]
            and message["content"]
            not in {ACON_SYNTHETIC_ASSISTANT, ACON_SYNTHETIC_USER}
        )
    ):
        raise ValueError("ACON preserved message mismatch")
