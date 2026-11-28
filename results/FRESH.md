# A constrained planner gets 70 of 100 fresh questions right

With all eight facts available, the revised planner answered 70 questions correctly. The direct model answered 50 correctly and the original planner answered 15. After removal of the final supporting fact, the revised planner abstained on all 70 questions it had previously answered correctly. It still issued five answers across the full set.

## Comparison on the same questions

Each cell is a count. Correct means a normalized exact match with the original reference answer. The hidden-fact columns count explicit abstentions. The reference path is broken on every hidden-fact case, so repeating the original label can earn a string match without answering from the evidence.

| System | All facts correct, 1 hop / 50 | All facts correct, 2 hops / 50 | All facts correct / 100 | Fact hidden, abstained, 1 hop / 50 | Fact hidden, abstained, 2 hops / 50 | Fact hidden, abstained / 100 |
|---|---:|---:|---:|---:|---:|---:|
| Direct Gemma 3 1B | 34 | 16 | 50 | 0 | 0 | 0 |
| Original planner | 8 | 7 | 15 | 50 | 45 | 95 |
| Revised planner | **40** | **30** | **70** | 49 | 46 | **95** |

Full evidence made the difference between the two planners visible. The original abstained on 80 complete cases and got 15 of its 20 issued answers right. The revision abstained on 23 complete cases and got 70 of 77 issued answers right. Against the direct model, the revision gained six exact matches on one-hop questions and 14 on two-hop questions.

The comparisons are paired. The revised planner alone was correct on 34 questions where the direct model missed, and direct alone was correct on 14 (two-sided exact McNemar *p* = 0.0055). Against the original planner, the corresponding counts were 56 and 1 (*p* = 8.05 × 10⁻¹⁶). These unadjusted comparisons describe this curated sample. [Evaluation protocol](FRESH_PROTOCOL.md)

## What happened after deleting one fact

| System | Issued an answer / 100 | Returned the original label / 100 | Changed from full-evidence correct to abstaining |
|---|---:|---:|---:|
| Direct | 100 | 8 | 0 of 50 |
| Original planner | 4 | 0 | 14 of 15 |
| Revised planner | 5 | 0 | 70 of 70 |

The original planner also reported one ambiguous case, which counts separately from its 95 explicit abstentions. The revised planner’s five issued answers were all wrong with full evidence too. Removing the target edge left the wrong paths it had chosen intact. The original answer label remained visible elsewhere in 25 of the 100 incomplete packs.

## What changed

The direct model and original planner retain the prompts and code from `f472b1f`. The revised planner matches whole question-token spans to labels in the supplied graph and asks the same model to choose an anchor and up to two predicates from its visible vocabulary. It combines the model’s choices with lexical matches to relation names. For those candidate predicates, it tries the possible orders and directions, rejects a path that returns to its starting entity, and answers only when the viable paths agree on an endpoint. The recording preserves both the neural proposal and selected predicates for inspection. [Revised implementation](../traceqa/planner_v2.py)

This is a system-level comparison. The direct and original methods show triples to Gemma. The revised method derives candidate anchors and predicates from the same triples, and its executor uses the visible facts to resolve direction and check reachability. The planner was developed on 20 earlier questions, then frozen at `d9072b0` before fresh inference. The evaluation pack and scoring protocol were frozen separately at `fab464b`.

## A repaired path and a remaining failure

The current demo opens on `kqa-val-08891`, a question about the elevation of Fiji’s capital. The revised planner followed F1 backward from Fiji to Suva and F5 forward to the recorded elevation of **0 metre**. Direct Gemma also returned **0 metre**. The original planner searched for a forward edge named `capital` and abstained. When F5 was hidden, the revised planner abstained and direct Gemma returned **5 metre**, the value associated with Cebu City in F7. [All facts](https://kalwardin-dronzer.github.io/traceqa-demo/?case=kqa-val-08891&condition=full) · [F5 hidden](https://kalwardin-dronzer.github.io/traceqa-demo/?case=kqa-val-08891&condition=withheld)

The first two-hop case in the frozen evaluation order, `kqa-val-02493`, asks when the person identified in the snapshot as Hayden Christensen’s spouse began working. Direct answering produced **1964**. The original planner named both relations but tried `spouse` in the forward direction and stopped. The revised planner followed F7 backward to **Rachel Bilson**, then F4 forward to **1998**, the reference answer. With F4 hidden, it abstained.

In `kqa-val-10936`, the question asks when the football club headquartered in Darlington was established. The revised planner correctly reached **Darlington F.C.**, but treated that intermediate entity as the answer and skipped its inception date. The direct model returned the correct year, **1883**, under full evidence. A citation can verify an executed hop even when the plan stops too early.

| Remaining wrong answers under deletion | What the revised planner returned |
|---|---|
| `kqa-val-10936` | The football club instead of its founding year. |
| `kqa-val-02958` | The record label Zetima instead of its inception year. The lexical rule dropped the model's second predicate in the full-evidence run. |
| `kqa-val-09552` | Redwood City’s country instead of its county’s founding year. |
| `kqa-val-07844` | An organization headquartered in Charlottesville instead of a person born there. |
| `kqa-val-00911` | Palermo’s area instead of the province’s website. |

## Reproduce and interpret

Run `python -m traceqa score` to recompute the results offline. To repeat inference with a local Ollama service, run `python -m traceqa evaluate --split fresh --output .cache/reproduction.json`. The recorded model is `gemma3:1b` with digest prefix `8648f39daa8f`, Ollama 0.40.17, temperature 0 and seed 42. [Raw predictions and fingerprints](fresh.json) · [Interactive inspector](../docs/index.html)

The 100 fresh questions share no case IDs, normalized question text, or anchored programs with the previous 120 cases. All systems see small subgraphs that include the reference path before deletion. All 50 fresh two-hop cases end in an attribute value, such as a date or username. These results measure short-path reasoning on this pack. Open-domain retrieval and two-hop entity answers need separate evaluation. [Data provenance and license](../data/README.md)
