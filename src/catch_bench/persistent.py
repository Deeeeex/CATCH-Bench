"""Checkpointed Mem0 ingestion and probe-time search in isolated local stores."""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .baselines import ACTIVE_CONTEXT_BUDGET, count_tokens, render_events
from .summary import checkpoint_chunks

MEM0 = "mem0_oss_agent_memory"
INSTRUCTIONS = (
    "Extract only durable agent-task state: current confirmed facts, bindings, "
    "rules, exceptions, transitions, deadlines, dependencies, and explicit "
    "uncertainty. Preserve which statement supersedes an older statement. Do "
    "not infer, predict, or store tentative examples as current state. The "
    "future continuation is unknown."
)


def check_config():
    for name in ("CATCH_MEM0_DIR", "CATCH_MINILM_PATH", "CATCH_MODEL"):
        if not os.environ.get(name):
            raise ValueError(f"Set {name} before running Mem0")
    os.environ.setdefault("MEM0_TELEMETRY", "false")
    from mem0 import Memory

    return Memory


@contextmanager
def _open(directory):
    memory_cls = check_config()
    config = {
        "version": "v1.1",
        "history_db_path": str(directory / "history.sqlite"),
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "catch_memories",
                "embedding_model_dims": 384,
                "path": str(directory / "qdrant"),
                "on_disk": True,
            },
        },
        "embedder": {
            "provider": "huggingface",
            "config": {"model": os.environ["CATCH_MINILM_PATH"]},
        },
        "llm": {
            "provider": "openai",
            "config": {
                "api_key": "local",
                "is_reasoning_model": False,
                "max_tokens": 1024,
                "model": os.environ["CATCH_MODEL"],
                "temperature": 0.0,
                "top_p": 1.0,
                "openai_base_url": os.environ.get(
                    "CATCH_MEM0_BASE_URL", "http://127.0.0.1:8080/v1"
                ),
            },
        },
        "custom_instructions": INSTRUCTIONS,
    }
    memory = memory_cls.from_config(config)
    memory.llm.client.max_retries = 0
    calls = []
    memory.llm.config.response_callback = lambda *_: calls.append(1)
    try:
        yield memory, calls
    finally:
        for owner in ("llm", "vector_store", "embedder"):
            client = getattr(getattr(memory, owner, None), "client", None)
            close = getattr(client, "close", None)
            if callable(close):
                close()


def ingest(case_id, trajectory):
    root = Path(os.environ["CATCH_MEM0_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=root) as stage:
        directory = Path(stage) / "snapshot"
        directory.mkdir()
        for i, chunk in enumerate(checkpoint_chunks(trajectory)):
            with _open(directory) as (memory, calls):
                memory.add(
                    render_events(chunk),
                    run_id=case_id,
                    metadata={"checkpoint_index": i},
                )
                if len(calls) != 1:
                    raise ValueError("Expected one Mem0 generation per checkpoint")
        directory.rename(root / name)
    return {"snapshot": name}


def readout(case_id, store, question):
    root = Path(os.environ["CATCH_MEM0_DIR"])
    name = store["snapshot"]
    if uuid.UUID(name).hex != name:
        raise ValueError("Invalid Mem0 snapshot identifier")
    with tempfile.TemporaryDirectory() as stage:
        directory = Path(stage) / "readout"
        shutil.copytree(root / name, directory)
        with _open(directory) as (memory, calls):
            results = memory.search(question, filters={"run_id": case_id}, limit=50)
            if calls:
                raise ValueError("Mem0 search invoked a generation")
    native = results.get("results", []) if isinstance(results, dict) else results
    lines = []
    for index, item in enumerate(native, 1):
        value = item.get("memory") or item.get("data")
        if isinstance(value, str) and value.strip():
            line = f"[MEM0 RESULT {index}]\n{value.strip()}"
            if count_tokens("\n\n".join([*lines, line])) <= ACTIVE_CONTEXT_BUDGET:
                lines.append(line)
    return (
        "\n\n".join(lines)
        if lines
        else "[MEM0 RESULT]\nNo memory was returned for this continuation."
    )
