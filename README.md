# TraceQA

**Can a language model answer a question when the facts support it and abstain when a link is missing?** TraceQA compares direct answering, a model-generated graph program, and a revised planner that grounds its choices in the visible graph. All three use the same Gemma 3 1B weights.

On 100 fresh questions with complete evidence, the revised planner scored **70/100**, the direct model **50/100**, and the original planner **15/100**. Removing one supporting fact made the revised planner abstain on all 70 of its previously correct answers. Five incomplete cases still elicited an answer. [Fresh findings and failure analysis](results/FRESH.md) · [Original experiment](results/EXPERIMENT.md)

## Try the inspector

**Open `docs/index.html` in any modern browser.** This self-contained demo includes every recorded comparison and runs offline. You can send the file as an attachment. [Standalone demo file](docs/index.html)

To serve the same interface locally, run this command from the repository root with Python 3.11 or later and open the address it prints.

```sh
python -m traceqa serve
```

Choose a question, switch between the original and revised execution traces, and click a fact ID to inspect its evidence. **Hide one fact** shows how each system responded when the final supporting edge was removed. **Results** shows all three systems' accuracy with complete evidence and abstention after deletion.

![TraceQA comparing the direct answer and the two planner runs on a fresh question](docs/inspector.png)

Regenerate the standalone demo after changing the interface or recording.

```sh
python -m traceqa export
```

## How the experiment works

1. **Construct the evidence.** Package each question with eight shuffled facts, including the verified path and distractors. The development, original evaluation, and fresh evaluation packs have disjoint questions and anchored reference programs. [Data and sampling](data/README.md)
2. **Run three systems.** The direct model returns an answer or null. The original planner generates entities, relations and directions. The revised system extracts candidate anchors from question mentions, selects relations, and grounds the path in the graph. Each receives the same question and visible evidence. The revised planner derives its model input from that evidence. [Comparators](traceqa/model.py) · [Revised planner](traceqa/planner_v2.py) · [Executor](traceqa/graph.py)
3. **Intervene and repeat.** Remove the final reference-path fact and rerun each system. A graph check excludes alternate one- and two-edge routes to the reference answer after removal. Each recording stores the evidence hash, predictions, and returned plans and citations. [Raw fresh runs](results/fresh.json) · [Evaluation protocol](results/FRESH_PROTOCOL.md)

The task measures reasoning over a supplied subgraph. Full-graph retrieval, longer chains, and aggregation fall outside this evaluation. A valid citation shows what the executor followed. It takes a separate comparison with the question and reference answer to find a valid path that answers the wrong question.

## Reproduce the results

Verify the shipped recordings and run the regression suite with no model installation.

```sh
python -m traceqa score
python -m unittest discover -s tests -v
```

For fresh inference, start a local Ollama service and install the Gemma tag. The evaluation caches each completed call by model digest, runtime version, inference code, and input so interrupted runs can resume. Raw latencies include local request and model time. [Model listing](https://ollama.com/library/gemma3:1b) · [Structured output API](https://docs.ollama.com/capabilities/structured-outputs)

```sh
ollama pull gemma3:1b
python -m traceqa evaluate --split dev --limit 2 --output .cache/smoke.json
python -m traceqa score --cases data/dev.json --results .cache/smoke.json
python -m traceqa evaluate --split fresh --output .cache/reproduction.json
python -m traceqa score --results .cache/reproduction.json
```

Ask a new question over an existing development pack, or inspect the historical two-system benchmark.

```sh
python -m traceqa ask kqa-train-44354 "Who owns Avalon Hill?" --cases data/dev.json
python -m traceqa serve --cases data/eval.json --results results/benchmark.json
```

The [worked notebook](notebooks/worked_examples.ipynb) contains three executed development examples covering reverse traversal, a two-hop entity lookup, and an attribute value. Adapted KQA Pro questions and facts are distributed under CC BY-SA 4.0. [Data attribution and license](data/README.md#attribution-and-license)
