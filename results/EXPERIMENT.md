# When does checking the graph help?

Gemma 3 1B answered 56 of 100 questions correctly when asked to answer directly. Generating a plan and executing it produced 18 correct answers. The executor made each returned path inspectable, but an incorrect plan frequently stopped at a missing edge even when the evidence contained the answer.

## Design

The comparison covers 50 one-hop and 50 two-hop questions from the KQA Pro validation split. Each full pack contains eight facts. Each withheld pack contains the same facts in the same order with the final supporting edge removed. Neither the target answer, the hop count, nor the reference plan appears as an annotation in the model input. The four handwritten demonstration questions and their facts are shared between methods. Each method sees a demonstration output in its own format.

Each of the two systems made a fresh model call under each condition, for 400 recorded predictions. The model ran via Ollama 0.40.17 with temperature 0, seed 42 and prompt version `traceqa-v1`. The JSON recording pins the model digest, inference-code fingerprint, case-pack fingerprint and per-run evidence hashes. [Recording](benchmark.json) · [Prompt and decoding settings](../traceqa/model.py)

## Answer accuracy with complete evidence

| Metric | One hop (50) | Two hops (50) | Overall (100) |
|---|---:|---:|---:|
| Direct exact matches | 29 | 27 | **56** |
| Hybrid exact matches | 9 | 9 | **18** |

Exact match uses Unicode NFKC normalization, case folding and whitespace normalization. It preserves punctuation and numeric content. All questions count in the denominator, including abstentions. The systems agreed on 9 correct answers. Direct alone got 47 right, hybrid alone got 9 right, and both missed 35.

The direct model answered every question. The hybrid answered 23 and abstained on 77. Of the 23 answers it returned, 18 matched the label (78.3%). That rate describes accuracy conditional on answering. Its coverage was only 23%. Replaying the annotated plans reached the correct endpoint on all 100 complete packs, an oracle check of the data and executor.

## Removing one supporting fact

| Explicit abstentions | One hop (50) | Two hops (50) | Overall (100) |
|---|---:|---:|---:|
| Direct | 0 | 0 | **0** |
| Hybrid | 47 | 44 | **91** |

The 91 hybrid abstentions include 75 questions it also declined with complete evidence. Among the 23 it originally answered, it switched to abstention on 16. Among its 18 originally correct answers, it switched on 15. On two other questions it changed from abstaining to answering after the deletion. Rerunning the planner can select a different path.

The direct model returned the original label on 12 of the incomplete packs. The hybrid produced nine answers on incomplete packs, all different from the reference label. All nine had an executable trace through visible facts. A model can still choose the wrong starting entity or follow a relation unrelated to the question. In 36 incomplete packs the original answer label is visible elsewhere, although the required connection has been broken.

## Two cases to inspect

**A useful proof.** In `kqa-val-09398`, the direct answer to the Birkbeck username question is `PinkFloyd`. The hybrid uses F5 to reach the University of London and F8 to retrieve `UoLondon`. Hiding F8 leaves the first hop intact and the second without a match. To inspect this historical run, use `python -m traceqa serve --cases data/eval.json --results results/benchmark.json`.

**A costly direction error.** In `kqa-val-05487`, both systems identify the University of Delhi as a place where Amitabh Bachchan studied. The question asks which college is affiliated with that university. The direct model stops at the university. The planner finds the right second relation, `affiliation`, but requests it in the forward direction. The executor abstains. Following the edge backward reaches St. Stephen's College.

## Audit of 20 two-hop cases

These are the first 20 two-hop cases in the frozen evaluation order, using full evidence. To make the categories mutually exclusive, the audit checks start entity, step count, then each step’s relation and direction in execution order. It records the first difference from the reference program. Other differences can occur in the same plan.

| First difference | Count | What happened |
|---|---:|---|
| Starting entity | 9 | Several plans started at the intermediate person or organization. Others selected an unrelated distractor. |
| Direction | 4 | The model named the reference relation and traversed it in the opposite direction. |
| Relation | 3 | The model selected a different relation from the same starting entity. |
| Step count | 1 | A two-hop request became a single operation. |
| Exact reference plan | 3 | All three executed to the reference answer. |

| Case ID suffix | Observation from the recorded plan |
|---|---|
| 09776 | Started at *Ally McBeal*. The question names DePauw University. |
| 00136 | Started at *Lawrence of Arabia*, then selected `nominated for` in the screenwriter slot. |
| 07975 | Started at Shochiku, the distributor already reached by the reference first hop. |
| 00082 | Started at Dario Argento, the parent being sought in the first hop. |
| 00093 | Found Mickey Rourke’s school, then requested a date of birth for the school. |
| 10314 | Started at Geffen Records, the intermediate record label. |
| 00680 | Started at the football club. The reference starts at Monterrey and reverses the headquarters relation. |
| 06013 | Selected Neil Young as the starting entity in a question about the founder of Geffen Records. |
| 11112 | Retrieved an executable website fact for Hereford United F.C. The question starts from Dutchess County. |
| 10478 | Selected `parent organization` at Sony Interactive Entertainment where the program calls for `subsidiary`. |
| 05487 | Followed `affiliation` forward after the university lookup. The college is on the reverse edge. |
| 03918 | Started at a person who attended Scottish Church College, skipping the college anchor. |
| 11153 | Used the forward headquarters relation from Allahabad. The university points to the city. |
| 09851 | Requested a single dissolution step. The reference first finds the organization through an allegiance edge. |
| 00023 | Matched both reference steps from Johnny Yong Bosch through sport to IPTC Newscode. |
| 01179 | Reversed the `founded by` edge from General Electric. |
| 03169 | Started at *Superman Returns* in a question naming the Apache Software Foundation. |
| 07700 | Tried the forward sibling edge. This snapshot encodes the relevant fact in the reverse direction. |
| 04466 | Matched both steps from Marillion through its formation location to the dialing code. |
| 02392 | Matched the spouse and ISNI steps from Johnny Cash. |

## Scope and the next experiment

These results describe a single small model and a curated linear subset with gold-assisted evidence selection. Only 12 of the 50 two-hop validation cases end at an entity. The other 38 end at an attribute value. The systems share a graph snapshot and many relation names. Broader claims need a separately sampled evaluation, additional models and a retrieval stage.

The audit points to a specific follow-up experiment. Have the planner select a start from entities mentioned in the question and choose directed relations from a constrained vocabulary. Track exact match, answered coverage, and the change in abstention under deletion on a fresh split. Evaluating that change on fresh questions would keep this diagnostic set from becoming the tuning target.

Questions, facts and example labels are adapted from KQA Pro under CC BY-SA 4.0. [Sampling, license and source attribution](../data/README.md)
