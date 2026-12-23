# Experiment protocol: Same Budget, Two Worlds

This protocol defines a reproducible 200 Colab Compute Unit (CU) comparison of
two ways to obtain a C# coding model:

- **World A (85 CU):** pre-train a ~125M-parameter causal Transformer from scratch.
- **World B (85 CU):** fine-tune an existing small language model (`Qwen/Qwen2.5-Coder-1.5B`).
- **Buffer (30 CU):** smoke tests, data preparation, tokenizer training, and evaluation.

The scientific question is whether, under the same paid Colab budget, a small
model trained from scratch on C# can match a fine-tuned general code SLM on
C# function synthesis scored by real `dotnet build` (Compile Rate) and
`dotnet test` (Pass@1).

## Budget split

| Bucket    | Compute Units | Purpose                                                                                                                         |
|-----------|--------------:|---------------------------------------------------------------------------------------------------------------------------------|
| World A   |            85 | Tokenizer already counted in the buffer; causal pre-training on permissive C# plus a short C# function / xUnit formatting stage |
| World B   |            85 | LoRA / QLoRA / full fine-tune of Qwen2.5-Coder-1.5B on the same C# function / xUnit training split                              |
| Buffer    |            30 | Environment smoke tests, dataset streaming checks, Drive I/O, zero-shot baseline generation, checkpoint evaluation              |
| **Total** |       **200** | Google AI Pro monthly Colab allotment used as the experimental envelope                                                         |

Do not spend World A or World B units on evaluation. Evaluation belongs to the
30 CU buffer and can also run on CPU after the GPU work is finished.

## Hardware

Use one GPU tier for the entire comparison.

| Role     | GPU         | VRAM  | Notes                                          |
|----------|-------------|-------|------------------------------------------------|
| Default  | NVIDIA L4   | 24 GB | Preferred for both worlds                      |
| Optional | NVIDIA A100 | 40 GB | Allowed only if **both** worlds use A100 40 GB |

Do not mix L4 World A with A100 World B. Record the live CU/hour rate from the
Colab Resources panel at the start of every session; published tables drift.

Approximate late-2026 rates used by `BudgetTracker` when a live reading is not
logged:

| GPU tier   | CU / hour (planning default) |
|------------|-----------------------------:|
| L4 24 GB   |                         1.94 |
| A100 40 GB |                         5.40 |

At 1.94 CU/hour, 85 CU is about 44 L4-hours. At 5.40 CU/hour, 85 CU is about
16 A100-hours.

## Checkpoints and metrics

Evaluate the **same** starter C# benchmark (and optionally MultiPL-E
`humaneval-cs`) at these World A / World B spend levels:

| Checkpoint | Meaning                                                                                             |
|------------|-----------------------------------------------------------------------------------------------------|
| 0 CU       | World A: randomly initialized model after tokenizer training. World B: zero-shot Qwen2.5-Coder-1.5B |
| 5 CU       | Early training                                                                                      |
| 15 CU      | Short-horizon comparison                                                                            |
| 40 CU      | Mid-budget comparison                                                                               |
| 85 CU      | Full world budget                                                                                   |

Primary metrics:

1. **Compile Rate** — fraction of tasks for which `dotnet build` succeeds.
2. **Pass@1** — fraction of tasks for which `dotnet test` (xUnit) succeeds on the first completion.

Generation settings must stay fixed across checkpoints: greedy decoding,
identical prompt template, identical max new tokens, identical stop rules.

## World A procedure

1. Mount Google Drive and create `/content/drive/MyDrive/csharp-slm-200cu/world_a`.
2. Stream permissively licensed C# from Hugging Face (`bigcode/starcoderdata`, `csharp` split, or The Stack C# subset).
3. Train a byte-level BPE tokenizer with vocabulary size in `[16000, 32000]` (default 32000). Tokenizer training is charged to the 30 CU buffer.
4. Instantiate `LlamaForCausalLM` at approximately 125M parameters.
5. Pre-train with the budget tracker running. When consumed CU reaches 5, 15, 40, or 85, save a Drive checkpoint and append a JSONL event.
6. After raw pre-training, spend any remaining World A budget on C# function / xUnit formatting using `benchmarks/train_csharp_functions.jsonl`.
7. If Colab disconnects, remount Drive, call `BudgetTracker.resume()`, load the latest checkpoint, and continue.

## World B procedure

1. Mount Drive and create `/content/drive/MyDrive/csharp-slm-200cu/world_b`.
2. Evaluate the zero-shot baseline at 0 CU **before** any optimizer step. Charge generation/eval to the buffer.
3. Fine-tune `Qwen/Qwen2.5-Coder-1.5B` on the same training split used for World A formatting.
4. Default method is QLoRA (4-bit) so the run fits on an L4. LoRA and full fine-tuning are configurable.
5. Save Drive checkpoints at 5, 15, 40, and 85 CU with the same tracker used in World A.

## Evaluation procedure

Notebook `03_evaluate_and_plot.ipynb`:

1. Install the .NET 8 SDK in Colab.
2. Install `csharp_slm_eval`.
3. For every checkpoint, generate one completion per starter task.
4. Run `python -m csharp_slm_eval evaluate` so Compile Rate and Pass@1 come from real `dotnet` processes in isolated temporary directories.
5. Write CSV/JSONL summaries and plot World A vs World B vs the zero-shot baseline.

The harness extracts C# from markdown fences, writes a temporary project,
runs `dotnet build`, then `dotnet test`, and deletes the temporary directory
unless `--keep-workdir` is set.

## Colab session constraints

Google AI Pro does **not** include background execution. Sessions stop when the
browser disconnects or the idle timeout fires.

Required practices:

- Mount Google Drive at the start of every notebook.
- Write checkpoints and `budget.jsonl` to Drive, never only to `/content`.
- Keep a local copy of the last checkpoint path in the JSONL log so resume is automatic.
- Log CU at least every few minutes. Prefer a live remaining-CU reading from the Resources panel when you can copy it; otherwise the tracker estimates consumption from wall-clock time and the configured CU/hour rate.
- Disconnect the runtime yourself after a checkpoint if you are leaving the session. An idle GPU still spends CU.
- Re-run the setup cells after every reconnect; Colab does not persist the VM disk.

## Logging schema

Each JSONL line written by `BudgetTracker` contains:

- `timestamp` (UTC ISO-8601)
- `world` (`world_a` or `world_b`)
- `gpu_tier`
- `event` (`start`, `step`, `checkpoint`, `resume`, ...)
- `consumed_cu`
- `loss` and `step` when applicable
- `checkpoint_path` and `checkpoint_cu` at save points
- `remaining_cu` when a live Colab reading is supplied

## Reproducibility checklist

- Same GPU tier for both worlds
- Same starter tasks and prompt template
- Same decoding parameters
- Same checkpoint CU marks
- Drive-backed logs retained with the article artifacts
- `dotnet` SDK version recorded (`dotnet --version`)
- Random seeds recorded in each notebook config cell
