# TraceQA evaluation data

These packs measure grounded question answering given a small, relevant subgraph. Each question, answer and fact comes from the fixed KQA Pro release. A case ID such as `kqa-val-01234` points to zero-based row 1234 of the upstream validation file. The gold program is used during dataset construction and scoring. The predictors receive the question and the ordered visible facts. [Original dataset](https://github.com/shijx12/KQAPro_Baselines) · [Paper](https://aclanthology.org/2022.acl-long.422/)

| File | Source split | One hop | Two hops | Purpose |
|---|---|---:|---:|---|
| `dev.json` | train | 10 | 10 | Inspect paths, develop prompts, demonstrate behavior |
| `eval.json` | validation | 50 | 50 | Compare models on a fixed sample |
| `fresh.json` | validation | 50 | 50 | Compare the revised planner, original planner, and direct answering on new questions |

### Selection

The builder accepts linear KoPL programs that start with `Find` and use one or two `Relate` or `QueryAttr` operations. A final attribute lookup counts as one hop, e.g. an organization’s date of inception. Each `Relate` can run forward or backward. Its concept filter must hold for the unique result in the snapshot. Ambiguous start names, branching lookups, repeated nodes, and chains whose terminal value differs from the source answer are excluded. Numeric units and calendar dates retain the benchmark’s answer representation.

Candidates are shuffled with a fixed seed. Each hop stratum fills up to half its quota with entity answers, using all available entity-answer cases when fewer qualify. The remaining slots use literal answers. Of the 50 two-hop cases in the original evaluation, 12 terminate in entities and 38 in literals. All three packs share a knowledge base. Questions about historical or biographical facts use the snapshot’s labels and values.

### Fresh comparison set

The fresh sampler uses a separate fixed seed on the same upstream validation file. It excludes IDs, normalized question strings and complete reference programs from the 20 development and 100 original evaluation cases. A program key includes the normalized starting entity and the ordered sequence of relation names and traversal directions. The same uniqueness checks apply within the fresh set. Other questions can share individual entities, relations or question templates.

| Fresh case type | Eligible after exclusions | Selected |
|---|---:|---:|
| One hop, entity answer | 66 | 25 |
| One hop, literal answer | 278 | 25 |
| Two hops, entity answer | 0 | 0 |
| Two hops, literal answer | 68 | 50 |

The original evaluation exhausted the eligible two-hop entity questions. Every fresh two-hop question therefore ends with an attribute lookup. Evaluate differences between systems on the same fresh cases. The original and fresh sets have different answer-type distributions. The frozen fresh file has SHA-256 `58da0bb6076f47c9a7c086a1b162f4bcb4c843527df39cc11520e60bc1535432` with LF line endings.

### Evidence and withholding

Each eight-fact pack starts with the verified path. Distractors come from other facts with the same predicate, other facts about the path’s entities, and their neighbors. Global facts fill any remaining slots. The builder shuffles the pack and assigns position-based fact IDs. The compact graph and use of the reference path deliberately control retrieval quality. Scores apply to this subset and evidence-construction policy. Open-domain retrieval, ambiguous paths, aggregation and qualifier reasoning require separate evaluations.

The withheld condition removes the last supporting edge. The builder rejects distractors that would leave *any* undirected path of length one or two from the start to the answer after removal. This also rules out reciprocal evidence such as a surviving child edge when a father edge is hidden. Other facts may still name the target. Its label remains visible in an unrelated edge after withholding in 36 of the original 100 cases and 25 of the fresh 100 cases.

### Reproduce the pack

From the repository root, use Python 3.11 or later. The first command downloads three checksum-verified inputs (about 178 MB total) to `.cache/kqa-pro/`. Existing packed JSON files allow the experiment to run offline.

```sh
python scripts/prepare_kqa.py --download
python scripts/prepare_kqa.py --fresh --download
python -m unittest discover -s tests -p test_data.py -v
python -m unittest discover -s tests -p test_fresh_data.py -v
```

For a local copy, pass `--source-dir PATH`. To verify regeneration without replacing the checked-in packs, add `--out-dir PATH`. The builder pins the mirror at revision `0b26da66cec9a4d1e42bde3560aeae9f89f6433b`, checks SHA-256 for each upstream file and reads JSON without executing repository code. The tests verify pack fingerprints, split membership, gold traversal, uniqueness, and missing-edge controls. [Pinned mirror](https://huggingface.co/datasets/drt/kqa_pro/tree/0b26da66cec9a4d1e42bde3560aeae9f89f6433b)

### Attribution and license

Shulin Cao, Jiaxin Shi, Liangming Pan, Lunyiu Nie, Yutong Xiang, Lei Hou, Juanzi Li, Bin He, and Hanwang Zhang created KQA Pro. The authors distribute the dataset under Creative Commons Attribution-ShareAlike 4.0 International. The adapted data in `dev.json`, `eval.json`, and `fresh.json` use the same license. TraceQA selected records, normalized triples and literal values, constructed distractor packs, and added path annotations and local fact IDs. [KQA Pro, ACL 2022](https://aclanthology.org/2022.acl-long.422/) · [Authors’ dataset license statement](https://github.com/shijx12/KQAPro_Baselines#kqa-pro-baselines) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
