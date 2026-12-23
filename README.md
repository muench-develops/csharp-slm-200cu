# Same Budget, Two Worlds

Reproducible 200 Colab Compute Unit benchmark and article companion:

**Pre-training a ~125M C# Transformer from scratch vs. fine-tuning a small
language model, scored with real `dotnet build` and xUnit `dotnet test`.**

This repository contains the experiment protocol, Colab notebooks, a bundled
C# / xUnit starter benchmark, and the `csharp_slm_eval` Python package used to
compile, test, log compute-unit spend, and plot results.

## Budget

Google AI Pro includes **200 Colab Compute Units** per month. This experiment
spends them as follows:

| Bucket  | CU | Work                                |
|---------|---:|-------------------------------------|
| World A | 85 | Pre-train from scratch              |
| World B | 85 | Fine-tune `Qwen/Qwen2.5-Coder-1.5B` |
| Buffer  | 30 | Smoke tests, data prep, evaluation  |

Evaluate both worlds at **0, 5, 15, 40, and 85 CU** on the same GPU tier
(default **L4 24 GB**, optional **A100 40 GB**). Full rules live in
[`docs/experiment-protocol.md`](docs/experiment-protocol.md).

## Repository layout

```text
benchmarks/                 Starter eval tasks and the fine-tuning split
docs/experiment-protocol.md 200 CU protocol, checkpoints, Colab notes
notebooks/                  Colab notebooks for World A, World B, and eval
src/csharp_slm_eval/        Extraction, harness, budget tracker, plots, CLI
tests/                      pytest suite, including real dotnet checks
```

## Quick start (local evaluation)

```bash
python -m pip install -e ".[dev]"
# .NET 8 SDK is required for Compile Rate and Pass@1
python -m csharp_slm_eval validate-dataset --dataset starter
pytest
```

Evaluate model completions:

```bash
python -m csharp_slm_eval evaluate \
  --dataset starter \
  --completions outputs/world_b_cu85.jsonl \
  --output outputs/world_b_cu85.results.jsonl \
  --world world_b \
  --checkpoint-cu 85 \
  --gpu-tier L4
```

Each completions line is `{"task_id": "...", "completion": "..."}`.

Plot World A vs World B vs zero-shot:

```bash
python -m csharp_slm_eval plot \
  --results outputs/metrics.csv \
  --output-dir figures
```

## Colab workflow

1. Open `notebooks/01_world_a_pretrain_from_scratch.ipynb` in Google Colab, select an L4 runtime, mount Drive, and train until the World A tracker reaches 85 CU.
2. Open `notebooks/02_world_b_finetune_slm.ipynb` on the **same** GPU tier. Record the zero-shot baseline, then fine-tune to 85 CU.
3. Open `notebooks/03_evaluate_and_plot.ipynb`, install the .NET SDK, score every Drive checkpoint, and generate the comparison charts.

Google AI Pro has **no background execution**. Checkpoints and `budget.jsonl`
must live on Google Drive so a timed-out session can resume. Log the live
CU/hour rate from the Colab Resources panel; the tracker can also estimate
spend from wall-clock time.

## Metrics

- **Compile Rate:** share of tasks where `dotnet build` succeeds.
- **Pass@1:** share of tasks where the first completion passes the xUnit suite under `dotnet test`.

The harness runs each task in an isolated temporary directory, applies a
timeout, and deletes the directory afterwards.

## Optional MultiPL-E

```bash
python -m pip install -e ".[hf]"
python -m csharp_slm_eval validate-dataset --dataset multipl-e --limit 5
```

MultiPL-E `humaneval-cs` items are adapted to a console `Debug.Assert` runner
and compiled in Debug configuration.

## Development

```bash
python -m pip install -e ".[dev,hf]"
pytest
```

CI runs pytest, editorconfig-checker, a Trivy filesystem scan, and MegaLinter.

## License

MIT. See [LICENSE](LICENSE).
