# Reported results

[Download the formal comparison as CSV](formal.csv). Each row summarizes one route on 160 counterfactual pairs (320 variants). PCS is the fraction of pairs on which both variants received the correct state and action. Abstention is measured over variants. The CSV records rates as fractions and the table below shows counts. Horizon-specific columns use 53, 53 and 54 pairs at 32K, 64K and 128K. Confidence limits come from 10,000 bootstrap resamples clustered by 56 source cores.

| Route | Source-native PCS (pairs) | Fresh PCS (pairs) |
| --- | ---: | ---: |
| Sliding window 16K | 0/160 | 0/160 |
| Rolling summary | 42/160 | 47/160 |
| Mission-aware summary | 34/160 | 9/160 |
| ACON rolling compression | 2/160 | 1/160 |
| Structured causal state | 26/160 | 22/160 |
| LLMLingua-2 | 0/160 | 0/160 |
| BM25 | 158/160 | 26/160 |
| Lexical retrieval | 149/160 | 22/160 |
| Terra single-query retrieval | 155/160 | 138/160 |
| Terra multi-hop retrieval | 130/160 | 43/160 |
| BGE-M3 dense retrieval | 158/160 | 34/160 |
| Event index + lexical | 84/160 | 0/160 |
| Event index + multi-hop | 81/160 | 22/160 |
| Mem0 OSS | 34/160 | 5/160 |

These figures come from the frozen fourteen-route runs, before background strings were masked in the public trajectory files. Both splits retain terminal failures in the denominator. The splits draw on disjoint source cores. Differences across splits describe performance on different items.

[Replay a separate controlled Fresh evaluation](replay/) using archived final predictions with the public scorer. The fourteen-route comparison is available here at aggregate level.
