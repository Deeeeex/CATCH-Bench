# CATCH

**Counterfactual Assessment of Trajectory Context Handling for Long-Horizon Agents** · AAAI 2027

Jinhao Chen¹, Xinyu Li¹, Qinyi Jiang, Tianyu Wo²

¹ Equal contribution · ² Corresponding author

Can a context policy retain the state needed for a question it has yet to see? CATCH-Compose tests this with pairs of long trajectories. One necessary event changes across the pair. A route earns paired compositional success (PCS) only when it returns the correct state **and** action on both variants.

The two formal splits, **Source-Native** and **Fresh Semantic-Hard**, each contain 160 pairs across eight relation families and 32K, 64K and 128K token horizons. Fresh tests the readout of evidence when the probe's terms have little direct overlap with it. [Published results and replay data](results/)

## Run a pair locally

From a checkout of this repository, install Python 3.10+ dependencies and cache the benchmark tokenizer. The tokenizer setup requires network access on first use. Set `TIKTOKEN_CACHE_DIR` to a persistent path if the evaluation machine will be offline.

```sh
python -m pip install ".[parquet]"
catch-bench setup-tokenizer
catch-bench commit --trajectories examples/toy/trajectories.jsonl --out runs/toy/commits.jsonl
catch-bench prepare --commits runs/toy/commits.jsonl --probes examples/toy/probes.jsonl --out runs/toy/requests.jsonl
catch-bench answer --requests runs/toy/requests.jsonl --executor examples/toy_executor.py:answer --out runs/toy/predictions.jsonl
catch-bench score --predictions runs/toy/predictions.jsonl --probes examples/toy/probes.jsonl --gold examples/toy/scoring.jsonl
```

The example checks two counterfactual shipping decisions with a small deterministic executor. Expect `pair_success_count = 1`, `pair_count = 1` and `variant_accuracy = 1.0`. It illustrates the interface on a short, hand-written pair. The research results use long source-backed trajectories and a shared language-model executor.

## Run a formal split

Download the [CATCH dataset from Hugging Face](https://huggingface.co/datasets/DexterChan/CATCH) and use a local copy. Its card documents the public background-text redactions. Published scores were measured on the original frozen trajectories. Each stage takes its own input file. Use the same split in all stages and score Source-Native and Fresh separately. Commands accept JSONL, gzip-compressed JSONL and Parquet. Prepare both splits' complete trajectories as described in the dataset card.

```sh
DATA=/path/to/CATCH-dataset
SPLIT=source_native     # or fresh
RUN=runs/$SPLIT
catch-bench commit --policy lexical_single_shot --trajectories "$DATA/data/trajectories/$SPLIT.parquet" --out "$RUN/commits.jsonl"
catch-bench prepare --commits "$RUN/commits.jsonl" --probes "$DATA/data/probes/$SPLIT.parquet" --out "$RUN/requests.jsonl"
export CATCH_MODEL=your-local-model-id
catch-bench answer --requests "$RUN/requests.jsonl" --executor examples/local_executor.py:answer --out "$RUN/predictions.jsonl"
catch-bench score --predictions "$RUN/predictions.jsonl" --probes "$DATA/data/probes/$SPLIT.parquet" --gold "$DATA/data/scoring/$SPLIT.parquet" --output "$RUN/report.json"
```

The local executor expects a running chat-completions server at `http://127.0.0.1:8080/v1/chat/completions`. Set `CATCH_ENDPOINT` to your server's URL. Allocate context for up to 16,384 artifact tokens plus the full probe, messages and response. To use another model interface, pass `--executor path/to/reader.py:answer`. The function receives a list of system/user messages and returns a raw response string or a decoded output dictionary. Record the executor, model version and resource settings when reporting results.

## Evaluate a context policy

Use `catch-bench routes` to list the fourteen paper routes. A policy's identifier determines what it can retain and when it receives the probe.

| Envelope | Policy | How it selects context |
| --- | --- | --- |
| Pre | `sliding_window_16k` | Keep a suffix of complete events |
| Pre | `terra_rolling_summary` | Summarize each new checkpoint with the preceding summary |
| Pre | `terra_mission_aware_summary` | Pin the original task mission at each summary update |
| Pre | `acon_terra_rolling` | Use ACON's pinned history template and preserve its recent turn |
| Pre | `query_independent_structured_causal_state` | Build a typed state ledger with validated event references |
| Pre | `llmlingua2_task_agnostic` | Compress the pre-probe stream with LLMLingua-2 |
| Post | `rank_bm25_okapi` | Rank events with BM25Okapi |
| Post | `lexical_single_shot` | Rank by inverse-frequency-weighted query-term overlap |
| Post | `terra_single_shot_retrieval` | Generate one query from a 4K lexical seed, then retrieve |
| Post | `terra_iterative_multihop_retrieval_max` | Generate four successive queries with evidence previews |
| Post | `bge_m3_dense` | Rank events by BGE-M3 dense inner product |
| Hybrid | `event_index_lexical` | Build a bounded rare-term index, then fetch indexed payloads |
| Hybrid | `event_index_multihop_max` | Seed four query steps with the committed index, allow lexical previews for earlier queries, and rank final payloads by indexed terms |
| Hybrid | `mem0_oss_agent_memory` | Persist native Mem0 updates by checkpoint, then search a frozen per-case store |

**Checkpoint summarizers.** Run `commit --policy terra_rolling_summary --compressor examples/local_executor.py:compress` with the other commit arguments from above. The mission-aware, structured-state and ACON routes accept the same flag. Every update receives precisely the new events up to the next supplied checkpoint ID and its own prior memory. The local wrapper requests 1,024 completion tokens per update. Every committed artifact must fit 16,384 tokens.

**Generated-query readouts.** Pass `--planner examples/local_executor.py:answer` to `prepare`. The planner returns one JSON object with a single `query` key per step. Four-hop routes reject repeated queries. The final query combines the original question and the generated queries. The historical route IDs identify the paper's Terra configuration. Report your actual planner and executor.

**Package-backed routes.** Installation and model configuration for BM25, ACON, BGE-M3, LLMLingua-2 and Mem0 appear in [the adapter guide](ADAPTERS.md). Their upstream packages and weights have their own licenses. The public runner performs one attempt per step and retains failures in the score. The published runs used the paper's backend and retry protocol. A new executor, the masked public backgrounds and the operational settings can all affect a fresh evaluation.

For a pre-probe policy, implement a function that sees only ordered public events and checkpoint IDs. Return a nonempty text artifact of at most 16,384 tokens. Run `commit --policy my_policy.py:commit --track pre` and use the same remaining commands. A minimal example follows.

```python
def commit(trajectory):
    return trajectory["events"][-1]["content"]
```

For retrieval or indexed memory, select `--track post` or `--track hybrid`. Your commit function may return a JSON-serializable store. Pass `--readout my_policy.py:readout` to `prepare`. It calls `readout(store, probe)` with `question`, `action_choices`, `state_schema` and `state_legend`, and checks the returned artifact against the same token ceiling. Hybrid implementations should restrict readout to their declared committed index or memory. Keep private gold, pair membership and future probes out of the policy's environment. Separate files and processes enforce the argument boundary; plugin code runs with the caller's normal file permissions.

## Score existing predictions

Write one JSON record per variant. Each `case_id` identifies a trajectory. This example shows the complete record for one side of the toy pair.

```json
{"case_id":"toy-4a2b","output":{"decision":"act","action":"STEP-01","rationale":"The permit is valid and the seal is open.","state":{"seal":"open","permit":"valid"}}}
```

The response requires exactly `action`, `decision`, `rationale` and `state`. Use each field from the supplied schema exactly once. Acting requires an allowed action and all canonical state values. Abstaining requires `"decision":"abstain"`, `"action":null`, a nonempty rationale and a state object that can contain nulls. Represent an executor failure with `{"case_id":"…","status":"executor_error"}`. A missing row also counts as failure. Duplicate or unknown case IDs stop scoring so that a mixed split cannot silently change the denominator.

`catch-bench score` uses every reference pair. Its JSON summary includes PCS (`pair_success_rate`), state-only and action-only pair success, variant accuracy, structural validity, abstention, state-to-action mapping errors and a 95% percentile interval with 10,000 source-cluster bootstrap resamples. `--output report.json` retains pair- and variant-level outcomes for analysis.

## License

The software is released under the [MIT License](LICENSE). Original benchmark questions are released under CC BY 4.0. Upstream trajectory material is subject to its source terms, documented in the companion dataset card.
