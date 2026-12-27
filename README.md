# Hybrid Linear Attention Lab

**Softmax attention, linear attention, Gated DeltaNet and a 3:1 hybrid, compared locally on memory, decode latency, associative recall and state capacity.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Lint: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Typed: mypy](https://img.shields.io/badge/typed-mypy-blue.svg)](https://mypy-lang.org/)

## Overview

Softmax attention keeps a key-value cache that grows with every token, while linear attention and Gated DeltaNet compress the past into a fixed-size recurrent state. Hybrid models interleave a few softmax layers with many recurrent layers. This repository implements these sequence mixers from scratch in PyTorch and measures what each design remembers and what it costs.

Measuring this locally makes the trade-off concrete: a fixed state has constant decode memory, but it can forget or overwrite earlier associations. Every experiment saves its measured output to `results/*.json`, so the numbers below can be inspected and reproduced.

## Key Measured Results

Measured on an Apple M5 Max (18 cores, 36 GB RAM) on the Apple GPU (MPS), Python 3.12.13 and PyTorch 2.16.0 (see `results/00_machine.json`).

| Experiment | What was measured | Result |
|---|---|---|
| By hand (`01_by_hand.json`) | Read for key A after A was overwritten with [0, 7] | Delta read [0.0, 7.0]; linear read [4.2, 8.2]; softmax read [1.533, 3.376] |
| KV memory (`02_kv_memory.json`) | Analytical decode memory at 1,048,576 tokens, 32 layers, d_model 4096, fp16 | Softmax MHA 549.8 GB, GQA 137.4 GB, MLA 38.7 GB, 3:1 hybrid 9.69 GB, Gated DeltaNet 33.6 MB |
| KV memory (`02_kv_memory.json`) | Small POC model cache sizes, formula vs. measured tensors | Identical at 1,024, 4,096 and 16,384 tokens |
| Decode latency (`03_decode_latency.json`) | ms per token at 4,096 tokens of context | Gated DeltaNet 2.348, Softmax MHA 6.535, 3:1 hybrid 7.149, MLA 9.259, GQA 9.379 |
| Associative recall (`04_associative_recall.json`) | Recall accuracy with 16 key-value pairs (chance 0.03125) | Softmax MHA 1.000, linear attention 0.334, Gated DeltaNet 0.173 |
| Associative recall (`04_associative_recall.json`) | Recall accuracy with 24 key-value pairs | Linear attention 0.703, Softmax MHA 0.128, Gated DeltaNet 0.127 |
| State capacity (`05_state_capacity.json`) | Overwrite test, cosine similarity to the latest value | Delta 1.0, gated delta 1.0, gated linear 0.546, linear 0.515 |
| Long-context copy (`06_long_context_lm.json`) | Held-out accuracy on copying 32 symbols | 1.0 for all five models |
| Long-context copy (`06_long_context_lm.json`) | Decode ms per token at 4,096 tokens of context | Linear attention 1.311, Gated DeltaNet 1.759, Softmax MHA 3.662, MLA 4.187, 3:1 hybrid 5.078 |

In the associative-recall experiment the models have 2 layers, so the 3:1 hybrid contains only Gated DeltaNet layers and matches Gated DeltaNet (noted in the result file).

## Measured Result Snapshots

All charts below were drawn by `python -m poc figures` from the saved measurements in `results/*.json`.

### Six tokens by hand

![Cache growth and reads after six tokens for softmax, linear and delta memories](figures/by_hand_reads.png)

*A is written twice (A=3, then A=7): the softmax cache keeps both writes, while the delta rule replaces the old value of A.*

### Decode memory

![Decode memory against context length for KV caches and recurrent states](figures/kv_memory.png)

*KV caches grow with context length while recurrent states stay flat; at 1,048,576 tokens the analytical fp16 memory is 549.8 GB for softmax MHA and 33.6 MB for Gated DeltaNet.*

### Decode latency

![Milliseconds per token and cache size against context length](figures/decode_latency.png)

*At 4,096 tokens of context, Gated DeltaNet decodes fastest at 2.348 ms per token, and its cache stays constant in size.*

### Associative recall

![Recall accuracy against number of key-value pairs](figures/associative_recall.png)

*With 16 pairs, softmax MHA recalls with accuracy 1.000, linear attention 0.334 and Gated DeltaNet 0.173; with 2 layers the 3:1 hybrid holds only Gated DeltaNet layers.*

### State capacity and overwriting

![Recall similarity against pairs written, and overwrite test](figures/state_capacity.png)

*When one key is written 3 times, the delta and gated delta rules read back the newest value (cosine similarity 1.00), while linear and gated linear reads mix old and new values.*

### Key collisions

![Recall similarity against key overlap](figures/collisions.png)

*With 16 pairs in a state of size 16, every rule reads back a blurrier value as the keys overlap more.*

### Long-context copy task

![Copy accuracy, decode speed and decode memory for five mixers](figures/long_context_lm.png)

*All five models reach copy accuracy 1.000; at 1M tokens, decode memory is 1.07 GB for softmax MHA and 12.8 KB for linear attention and Gated DeltaNet.*

## Architecture and SOLID Design

| Module | Responsibility |
|---|---|
| `poc/attention/base.py` | `SequenceMixer` abstract base class and the three cache types: `KVCache`, `LatentCache`, `RecurrentState` |
| `poc/attention/softmax.py` | Softmax attention (MHA, GQA) and `MultiHeadLatentAttention` |
| `poc/attention/recurrent.py` | `LinearRecurrentMixer`: linear attention and Gated DeltaNet |
| `poc/attention/model.py` | `ModelConfig`, `Block` and `SequenceModel`, including the 3:1 hybrid layout |
| `poc/experiments/` | `Experiment` base class and one class per experiment; each returns plain data |
| `poc/results.py` | `ResultReader` / `ResultWriter` protocols and the JSON `ResultStore` |
| `poc/environment.py` | Device selection (Apple GPU when available) and machine description |
| `poc/figures.py` | Draws charts from saved results only |
| `poc/__main__.py` | Command line that wires the registries, store and figures together |

How the SOLID principles show up:

- **Single responsibility.** Mixers, experiments, result storage and plotting are separate modules.
- **Open/closed.** A new mixer or experiment is a new class; models are assembled from mixer choices in the configuration.
- **Liskov substitution.** Every mixer implements `SequenceMixer`, so blocks and experiments can swap mixers freely.
- **Interface segregation.** Caches expose only the operations a mixer needs, and result access is split into reader and writer protocols.
- **Dependency inversion.** Experiments and models depend on the `SequenceMixer` abstraction rather than a concrete mixer.

## Quickstart

```bash
git clone https://github.com/santoshshinde2012/hybrid-attention-lab.git
cd hybrid-attention-lab
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requires Python 3.12 or newer. Set `HYBRID_DEVICE=cpu` to run on the CPU instead of the Apple GPU.

```bash
python examples/by_hand.py         # six tokens traced step by step
python examples/first_model.py     # train small models to remember key-value pairs

python -m poc list                 # list the six experiments
python -m poc run by_hand          # run one experiment and save its results
python -m poc run                  # run every experiment
python -m poc figures              # redraw charts from saved results into figures/
python -m poc all                  # run every experiment and redraw every chart
```

`python -m poc run` and `python -m poc figures` accept `--figures DIR` to write charts to another folder.

## Experiments

| Name | Question |
|---|---|
| `by_hand` | Six tokens, traced step by step: a growing KV cache against a fixed-size state. |
| `kv_memory` | How decode memory grows from 1K to 1M tokens: KV caches against fixed recurrent states. |
| `decode_latency` | Token-by-token decode latency and throughput across context lengths. |
| `associative_recall` | Multi-query associative recall: can a fixed-size state remember many key-value pairs? |
| `state_capacity` | Memory capacity and decay: how many pairs fit in a fixed state, and what happens on overwrite. |
| `long_context_lm` | A structured-copy language task: loss, decode speed and memory side by side. |

## Project Structure

```
hybrid-attention-lab/
├── examples/
│   ├── by_hand.py
│   └── first_model.py
├── poc/
│   ├── attention/        # base, softmax, recurrent, model
│   ├── experiments/      # one class per experiment
│   ├── environment.py
│   ├── figures.py
│   ├── results.py
│   └── __main__.py       # python -m poc
├── figures/              # measured result charts (PNG)
├── results/              # measured outputs (JSON)
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Quality and Testing

```bash
ruff check .     # lint
mypy             # type check poc/ and examples/ (targets set in pyproject.toml)
pytest           # unit and integration tests
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Santosh Shinde.
