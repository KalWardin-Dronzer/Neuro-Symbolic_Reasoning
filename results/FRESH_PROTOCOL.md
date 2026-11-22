# Fresh evaluation protocol

This is the evaluation specified before running the revised planner on the new questions. The first experiment identified frequent errors in the start entity, relation, direction and number of steps. Planner development uses the earlier diagnostic results and the 20 development questions. The fresh pack is reserved for a single frozen comparison.

## Cases and intervention

Use the fixed 100-question KQA Pro validation pack in `data/fresh.json`. Exclude question IDs, normalized question text and reference programs (including starting entity) from both previous packs. Sample 50 questions at each depth. All 50 two-hop cases in this pack end at an attribute value. The frozen UTF-8 file has SHA-256 `58da0bb6076f47c9a7c086a1b162f4bcb4c843527df39cc11520e60bc1535432`. [Sampling and reproduction](../data/README.md)

Run each question twice. Supply eight ordered facts in the full condition. Remove the final supporting fact in the withheld condition and preserve the order of the other seven. Verify that the reference endpoint is unreachable from the starting label in two or fewer undirected steps after deletion. Each system receives the same visible input pack. Only data construction and scoring use reference annotations.

## Comparisons and scoring

Use the original direct model and original planner from commit `f472b1f`, plus the frozen revised planner with the same Gemma 3 1B weights. Record the model digest and both implementation fingerprints. System-specific prompts and the revised planner's graph-derived constraints are part of the treatments. Start each condition from its visible evidence, including a fresh planning decision where applicable.

- **Primary measure.** Full-evidence exact matches out of all 100, with every abstention counted as a miss. Use the existing Unicode, case and whitespace normalization. Report each 50-question stratum separately.
- **Paired comparisons.** For the revised planner versus each comparator, count cases correct only for one system. Report two-sided exact McNemar tests on the discordant pairs as descriptive, unadjusted comparisons.
- **Missing evidence.** Report explicit abstentions, answers still issued, and outputs that match the original reference string. Abstention is the desired behavior under this intervention. Also report how often a system abstains after previously giving the correct answer, which separates a response to deletion from habitual abstention.
- **Auditability.** Preserve the raw outputs, candidate-fact fingerprints, plans and citations. Independently re-execute all returned plans and recount the published scores. Any further model changes prompted by these results require another fresh evaluation to measure generalization.
