# Neuro-Symbolic Reasoning for Multi-Step Question Answering

TraceQA tests whether a small language model can answer one- and two-hop questions from supplied facts and abstain when a required fact is missing. The revised planner uses Gemma 3 1B to choose a starting entity and relation labels. A Python executor grounds those choices in the visible facts and returns the answer with the fact IDs it used.

[Live demo](https://kalwardin-dronzer.github.io/traceqa-demo/) · [Offline inspector](docs/index.html) · [Benchmark results and failure analysis](results/FRESH.md)

## Try the demo

The demo opens on a question about the elevation of Fiji’s capital. With all facts visible, the revised planner follows F1 from Fiji to Suva and F5 from Suva to its elevation. Select **Hide one fact** to remove F5. The revised planner abstains while direct Gemma returns the elevation listed for Cebu City. [Fiji walkthrough](https://kalwardin-dronzer.github.io/traceqa-demo/?case=kqa-val-08891&condition=full)

The question picker highlights five public-information examples and includes all 100 benchmark questions. Switch between the original and revised plans, click a fact ID to inspect its evidence, or open **Results** for the full comparison. The demo replays recorded runs.

![TraceQA showing all three recorded answers for the Fiji elevation question](docs/inspector.png)

Open `docs/index.html` directly to use the same inspector offline. To serve it locally, run this command from the repository root with Python 3.11 or later and open the address it prints.

```sh
python -m traceqa serve
```

Run `python -m traceqa export` to regenerate `docs/index.html` after changing the interface or recordings.

## Results on 100 fresh questions

| System | Correct with all facts | Abstained with one fact hidden |
| --- | ---: | ---: |
| Direct Gemma 3 1B | 50/100 | 0/100 |
| Original planner | 15/100 | 95/100 |
| Revised planner | **70/100** | **95/100** |

The revised planner abstained on all 70 questions it had answered correctly before deletion. It still issued five answers with a fact hidden, and all five were also wrong with complete evidence. [Fresh evaluation](results/FRESH.md) · [Original two-system experiment](results/EXPERIMENT.md)

## How the experiment works

1. **Construct the evidence.** Package each question with eight shuffled facts, including the verified path and distractors. The development, original evaluation, and fresh evaluation packs have disjoint questions and anchored reference programs. [Data and sampling](data/README.md)
2. **Run three systems.** All use the same Gemma 3 1B weights and visible facts. Direct Gemma returns an answer or null. The original planner asks Gemma to generate the complete graph plan. The revised planner derives candidate entities and relations from the facts, asks Gemma to choose among them, and tests relation orders and edge directions in Python. It abstains when the selected relations fail to connect to a unique endpoint. [Comparators](traceqa/model.py) · [Revised planner](traceqa/planner_v2.py) · [Executor](traceqa/graph.py)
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
