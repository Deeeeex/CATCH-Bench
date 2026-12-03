# Fresh complete-evidence replay

This file contains the 320 original final responses from the Terra complete-evidence control run on October 25, 2026. Each variant received its required evidence and the executor returned a state and an action. This control measures whether the executor could solve a pair when given the evidence directly. All 160 Fresh Semantic-Hard pairs participated, with one new response per variant.

The formal fourteen-route comparison used context policies that had to retain or retrieve evidence. Its frozen aggregate scores are in [the main results table](../formal.csv). A separate three-executor experiment in the preprint supplied complete evidence to Terra, Sol and DS-Flash and scored 159, 160 and 159 of 160 pairs respectively. Its Terra responses came from a separate run on the same Fresh cases. The replay below reproduces the earlier complete-evidence control’s **160/160**.

## Score the responses

Install the repository with `python -m pip install '.[parquet]'` from its root. Set `DATA` to the directory containing the companion dataset’s `data/` folder. The replay reads only the predictions, probes and scoring references.

```sh
DATA=/path/to/CATCH-dataset
catch-bench score \
  --predictions results/replay/fresh_complete_terra_20261025.jsonl \
  --probes "$DATA/data/probes/fresh.parquet" \
  --gold "$DATA/data/scoring/fresh.parquet"
```

Expected paired compositional success is **160/160 (1.0)**. All 320 variants have the correct state and action. There are zero invalid outputs, abstentions or correct-state/wrong-action outputs. Replaying these answers requires no model calls.

## Provenance

The run used `gpt-5.6-terra` under the `complete_fresh_semantic_evidence_control` contract. Each line contains `case_id` and `output`, the exact final answer string from the recorded assistant response. The export was checked against the frozen per-response SHA-256 hashes and the recorded parsed outputs. Rows are sorted by `case_id`.

| Artifact | SHA-256 |
| --- | --- |
| Frozen run contract | `90a71f0342fa3acd382fc4f25599b1dd8239433de55ce9e2234420e6eb3fbcab` |
| Original output-freeze manifest | `a46d148bf82782ff0c7d496dddec037266c18dd6c1d606870b4e01a8cc466eea` |
| Public prediction JSONL | `cc125431a00800cb3900a93b7064fa98c911dccded76b499ce5eaf84ab27a4cd` |
