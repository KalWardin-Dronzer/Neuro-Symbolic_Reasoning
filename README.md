# TraceQA

**Can a language model tell when a fact it needs is missing?** TraceQA runs the same Gemma 3 1B model two ways. One call answers a question directly. The other identifies a starting entity and a sequence of relationships, then a Python executor follows them and cites the facts it used.

On 100 held-out KQA Pro questions, direct answering won on exact match, **56/100 to 18/100**. After one supporting fact was hidden, the hybrid abstained on **91/100** and the direct model on **0/100**. The hybrid also abstained on 77 complete cases. Inspecting those false abstentions reveals where its planner breaks down. [Experiment and error analysis](results/EXPERIMENT.md)

## Try the inspector

**Open `docs/index.html` in any modern browser.** This self-contained demo includes every recorded comparison and runs offline. You can send the file as an attachment. [Standalone demo file](docs/index.html)

To serve the same interface locally, run this command from the repository root with Python 3.11 or later and open the address it prints.

```sh
python -m traceqa serve
```

The opening question asks for the Twitter username of Birkbeck’s parent university in the dataset snapshot. The direct model chooses `PinkFloyd`. The hybrid follows **Birkbeck → University of London → UoLondon**. Click a fact ID in the execution trace, then choose **Hide one fact**. Both systems lose the username edge. The direct answer persists and the hybrid stops at the missing hop. This case was selected to illustrate the intervention. **Browse questions** includes all 100 cases and **Results** shows the aggregate.

![TraceQA showing recorded direct and graph-executed answers to the Birkbeck question](docs/inspector.png)

Regenerate the standalone demo after changing the interface or recording.

```sh
python -m traceqa export
```

## How the experiment works

1. **Construct the evidence.** Verify one- and two-hop paths against the KQA Pro snapshot. Package each question with eight shuffled facts, including the required path and distractors. Reserve 20 questions from the training split for development and 100 from the validation split for evaluation. [Data and sampling](data/README.md)
2. **Run the two systems.** Supply the same question, ordered triples, four synthetic demonstration inputs, model weights, and decoding settings. The direct task produces an answer or null. The planning task produces a start label and up to two directed steps. The executor returns a unique endpoint, a missing edge, or an ambiguity. [Model calls](traceqa/model.py) · [Executor](traceqa/graph.py)
3. **Intervene and repeat.** Remove the final reference-path fact and rerun *both* model calls from the edited evidence. A graph check excludes alternate one- and two-edge routes to the reference answer after removal. The recording stores the evidence hash, both predictions, latencies, executable plan, and citations. [Raw paired runs](results/benchmark.json)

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
python -m traceqa evaluate --split eval --output .cache/reproduction.json
python -m traceqa score --results .cache/reproduction.json
```

Ask a new question over an existing evidence pack using both live systems.

```sh
python -m traceqa ask kqa-val-09398 "Which university is Birkbeck's parent organization?"
```

The [worked notebook](notebooks/worked_examples.ipynb) contains three executed development examples covering reverse traversal, a two-hop entity lookup, and an attribute value. Adapted KQA Pro questions and facts are distributed under CC BY-SA 4.0. [Data attribution and license](data/README.md#attribution-and-license)
