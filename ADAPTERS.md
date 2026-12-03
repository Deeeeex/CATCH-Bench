# Package-backed routes

All examples use the trajectory, commit and request paths from the [main guide](README.md). The upstream code, prompts and model weights are obtained separately and retain their upstream licenses. Install optional dependencies only for the methods you use. Acquire model files once and point the variables below at local copies for offline evaluation.

| Route | Reference package or source | Local setup |
| --- | --- | --- |
| BM25 | `rank-bm25==0.2.2` | `python -m pip install '.[bm25]'` |
| ACON | `microsoft/acon` at `d63f9ae18959dc7215ff62899c94c5e8c56847ae` | `python -m pip install '.[acon]'`; set `CATCH_ACON_PATH` to that checkout |
| BGE-M3 | `FlagOpen/FlagEmbedding` at `7ed43d67ec03fbe5c31c0992dbfa941fb1860549` (1.4.0) | Install the pinned checkout. Set `CATCH_BGE_PATH` to local `BAAI/bge-m3` weights |
| LLMLingua-2 | `microsoft/LLMLingua` at `e0e9d99beb94098bbd924aa53c2c112eac41c758` (0.2.2) | Install the pinned checkout. Set `CATCH_LINGUA_PATH` to local `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` weights |
| Mem0 OSS | `mem0ai/mem0` at `d6d89c987bddf580870db14c69db974edfc5263c` (2.0.13) | Install the pinned checkout with local Qdrant and Hugging Face embedding support. Set the variables below |

**BM25** lowercases ASCII alphanumeric/underscore tokens, scores the sealed question against each event and admits complete events under the token budget. **BGE-M3** encodes the question and event contents, with an 8,192-token encoder maximum, dense vectors, float32 dot products and event batches of four. Set `CATCH_DEVICE` for BGE-M3 or LLMLingua-2; the default is `cpu`. **LLMLingua-2** targets 15,000 tokens and clips residual over-budget output to the 16,384-token prefix.

**ACON** reads and verifies the hashes of the upstream system template, history template and configuration inside your pinned checkout. Pass the same `--compressor` interface as for rolling summary. Its local CATCH adapter maps public roles into alternating turns, commits the summary and preserves the most recent turn across checkpoints.

**Mem0** uses a local Qdrant store and 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` embeddings. Configure a local model server before ingestion.

```sh
export CATCH_MEM0_DIR="$PWD/runs/mem0-stores"
export CATCH_MINILM_PATH=/models/all-MiniLM-L6-v2
export CATCH_MODEL=your-local-model-id
export CATCH_MEM0_BASE_URL=http://127.0.0.1:8080/v1
```

Run `commit --policy mem0_oss_agent_memory` and keep the store directory alongside the commit file for readout. Each variant receives its own database. Mem0 receives one add per checkpoint with an unknown future question. At readout the adapter copies the committed store, filters by case ID and requests up to 50 memories. It checks that add uses one generation and search uses none. Use a server with the chat-completions interface and a local embedding model. Raw case text is sent to the model server during ingestion.

The release tests exercise BM25 with the actual package and test the checkpoint, parser, budget and failure contracts with deterministic callbacks. The BGE-M3, LLMLingua-2 and Mem0 adapters expose the frozen method settings. Real model-weight inference for BGE-M3 and LLMLingua-2, the live Mem0 package, and generative model calls were not rerun during public packaging. The published scores come from the original frozen runs.
