#!/usr/bin/env python3
"""Generate the three Colab notebooks as valid nbformat v4 documents."""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def md(source: str) -> nbformat.NotebookNode:
    return new_markdown_cell(source.strip() + "\n")


def code(source: str) -> nbformat.NotebookNode:
    return new_code_cell(source.strip() + "\n")


def write_notebook(path: Path, cells: list[nbformat.NotebookNode]) -> None:
    notebook = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "colab": {"provenance": [], "gpuType": "L4"},
            "accelerator": "GPU",
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, path)
    print(f"Wrote {path}")


WORLD_A = [
    md(
        """
# World A — Pre-train a ~125M C# Transformer from scratch

This notebook spends **85 Compute Units** of the 200 CU envelope on World A:

1. Stream permissively licensed C# from Hugging Face.
2. Train a C# BPE tokenizer (16k–32k vocab; default 32k). Tokenizer work is charged to the 30 CU buffer.
3. Instantiate a ~125M-parameter `LlamaForCausalLM`.
4. Pre-train, then format on C# function / xUnit examples.
5. Save Google Drive checkpoints at **5, 15, 40, and 85 CU**.

Google AI Pro has **no background execution**. Every checkpoint and the
`budget.jsonl` log must live on Google Drive so a session timeout can resume.

Default GPU tier: **L4 24 GB**. Use A100 40 GB only if World B uses the same tier.
Read the live CU/hour rate from the Colab Resources panel and paste it below.
"""
    ),
    md("## 1. Mount Google Drive and install dependencies"),
    code(
        """
from google.colab import drive

drive.mount("/content/drive")
"""
    ),
    code(
        """
%pip install -q transformers datasets accelerate tokenizers sentencepiece huggingface_hub
"""
    ),
    code(
        """
import os
import sys
from pathlib import Path

REPO_URL = "https://github.com/muench-develops/csharp-slm-200cu.git"
REPO_DIR = Path("/content/csharp-slm-200cu")
if not REPO_DIR.exists():
    os.system(f"git clone {REPO_URL} {REPO_DIR}")
else:
    os.system(f"git -C {REPO_DIR} pull --ff-only")
%pip install -q -e {REPO_DIR}
sys.path.insert(0, str(REPO_DIR / "src"))
"""
    ),
    md("## 2. Experiment configuration"),
    code(
        """
from dataclasses import dataclass

@dataclass
class WorldAConfig:
    world: str = "world_a"
    gpu_tier: str = "L4"  # or "A100-40GB"
    cu_per_hour: float = 1.94  # replace with the live Colab Resources panel rate
    budget_cu: float = 85.0
    seed: int = 200
    vocab_size: int = 32000  # must stay inside [16000, 32000]
    max_seq_length: int = 1024
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3e-4
    format_learning_rate: float = 5e-5
    logging_steps: int = 20
    save_every_minutes: float = 10.0
    dataset_name: str = "bigcode/starcoderdata"
    dataset_config: str = "csharp"
    drive_root: str = "/content/drive/MyDrive/csharp-slm-200cu/world_a"

cfg = WorldAConfig()
drive_root = Path(cfg.drive_root)
ckpt_dir = drive_root / "checkpoints"
log_path = drive_root / "budget.jsonl"
tokenizer_dir = drive_root / "tokenizer"
for path in (drive_root, ckpt_dir, tokenizer_dir):
    path.mkdir(parents=True, exist_ok=True)
print(cfg)
print("Drive root:", drive_root)
"""
    ),
    md(
        """
## 3. Start or resume the Compute Unit tracker

If this runtime disconnected, remount Drive and re-run from here. The tracker
reloads `budget.jsonl`, restores consumed CU, and continues toward the next
checkpoint at 5, 15, 40, or 85 CU.
"""
    ),
    code(
        """
from csharp_slm_eval.budget import BudgetTracker

tracker = BudgetTracker(
    log_path=log_path,
    world=cfg.world,
    gpu_tier=cfg.gpu_tier,
    cu_per_hour=cfg.cu_per_hour,
    budget_cu=cfg.budget_cu,
)
if log_path.exists() and log_path.stat().st_size > 0:
    state = tracker.resume()
    print("Resumed World A from Drive log:", state)
else:
    tracker.start()
    print("Started World A budget tracker")
print("Next checkpoint CU:", tracker.next_checkpoint())
"""
    ),
    md("## 4. Stream C# pre-training text"),
    code(
        """
from datasets import load_dataset

def stream_csharp_texts(limit: int | None = None):
    dataset = load_dataset(
        cfg.dataset_name,
        data_dir=cfg.dataset_config,
        split="train",
        streaming=True,
    )
    seen = 0
    for row in dataset:
        text = row.get("content") or row.get("text") or ""
        if not text.strip():
            continue
        yield text
        seen += 1
        if limit is not None and seen >= limit:
            break

sample = list(stream_csharp_texts(limit=2))
print("Sample C# chars:", [len(item) for item in sample])
tracker.log(event="data_smoke", extra={"sample_docs": len(sample)})
"""
    ),
    md("## 5. Train the C# BPE tokenizer (16k–32k vocab)"),
    code(
        """
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors, decoders
from transformers import PreTrainedTokenizerFast

def train_or_load_tokenizer():
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    if tokenizer_json.exists():
        print("Loading tokenizer from", tokenizer_json)
        return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json))

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        min_frequency=2,
    )
    tokenizer.train_from_iterator(stream_csharp_texts(limit=20000), trainer=trainer)
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(tokenizer_json))
    fast = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_json),
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    fast.save_pretrained(tokenizer_dir)
    return fast

tokenizer = train_or_load_tokenizer()
print("Vocab size:", tokenizer.vocab_size)
assert 16000 <= cfg.vocab_size <= 32000
tracker.log(event="tokenizer_ready", extra={"vocab_size": tokenizer.vocab_size})
"""
    ),
    md("## 6. Build a ~125M-parameter Llama causal LM"),
    code(
        """
import torch
from transformers import LlamaConfig, LlamaForCausalLM, set_seed

set_seed(cfg.seed)

llama_config = LlamaConfig(
    vocab_size=max(tokenizer.vocab_size, cfg.vocab_size),
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    num_attention_heads=12,
    num_key_value_heads=12,
    max_position_embeddings=cfg.max_seq_length,
    rms_norm_eps=1e-5,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    tie_word_embeddings=False,
)

def latest_checkpoint() -> Path | None:
    checkpoints = sorted(ckpt_dir.glob("cu-*"), key=lambda p: p.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None

resume_ckpt = latest_checkpoint()
if resume_ckpt is not None:
    print("Loading model from", resume_ckpt)
    model = LlamaForCausalLM.from_pretrained(resume_ckpt)
else:
    model = LlamaForCausalLM(llama_config)

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameter count: {n_params / 1e6:.2f}M")
assert 100_000_000 <= n_params <= 150_000_000, n_params
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("Device:", device)
"""
    ),
    md(
        """
## 7. Pre-train until the next CU checkpoint

The loop estimates Compute Unit spend from wall-clock time and `cu_per_hour`.
When consumption crosses 5, 15, 40, or 85 CU, the model is saved to Drive and
the tracker records the checkpoint. Re-run this cell after a disconnect.
"""
    ),
    code(
        """
import math
import time
from torch.utils.data import IterableDataset, DataLoader

class TokenStream(IterableDataset):
    def __init__(self, tokenizer, seq_len: int):
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __iter__(self):
        buffer = []
        eos = self.tokenizer.eos_token_id
        for text in stream_csharp_texts():
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            buffer.extend(ids + [eos])
            while len(buffer) >= self.seq_len:
                chunk = buffer[: self.seq_len]
                buffer = buffer[self.seq_len :]
                tensor = torch.tensor(chunk, dtype=torch.long)
                yield {"input_ids": tensor, "labels": tensor.clone()}

def save_checkpoint(tag: str) -> Path:
    path = ckpt_dir / tag
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path

def maybe_checkpoint(loss_value: float | None, step: int) -> bool:
    tracker.log(event="step", loss=loss_value, step=step)
    if tracker.should_checkpoint():
        cu = tracker.next_checkpoint()
        path = save_checkpoint(f"cu-{int(cu):02d}")
        tracker.mark_checkpoint(cu, str(path))
        print(f"Saved checkpoint at {cu} CU -> {path}")
        return True
    if tracker.is_exhausted():
        path = save_checkpoint("cu-85-final")
        tracker.mark_checkpoint(85.0, str(path))
        print("World A budget exhausted")
        return True
    return False

optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
loader = DataLoader(
    TokenStream(tokenizer, cfg.max_seq_length),
    batch_size=cfg.per_device_batch_size,
)
model.train()
step = 0
accum = 0
running_loss = 0.0
optimizer.zero_grad(set_to_none=True)
last_save = time.time()

for batch in loader:
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs.loss / cfg.gradient_accumulation_steps
    loss.backward()
    running_loss += float(outputs.loss.detach().cpu())
    accum += 1
    if accum % cfg.gradient_accumulation_steps == 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % cfg.logging_steps == 0:
            avg = running_loss / cfg.logging_steps
            print(
                f"step={step} loss={avg:.4f} ppl={math.exp(min(avg, 20)):.2f} "
                f"cu={tracker.consumed_cu():.2f}/{cfg.budget_cu}"
            )
            running_loss = 0.0
            if maybe_checkpoint(avg, step):
                break
        elif (time.time() - last_save) / 60.0 >= cfg.save_every_minutes:
            path = save_checkpoint("latest")
            tracker.log(event="interim_save", step=step, checkpoint_path=str(path))
            last_save = time.time()
    if tracker.is_exhausted():
        maybe_checkpoint(None, step)
        break

print("World A pre-train cell finished. Snapshot:", tracker.snapshot())
"""
    ),
    md("## 8. Optional C# function / xUnit formatting on remaining World A budget"),
    code(
        """
from csharp_slm_eval.datasets import load_training_examples

examples = load_training_examples(REPO_DIR / "benchmarks" / "train_csharp_functions.jsonl")
print(f"Loaded {len(examples)} formatting examples")

if tracker.remaining_budget() > 0.5 and not tracker.is_exhausted():
    model.train()
    format_opt = torch.optim.AdamW(model.parameters(), lr=cfg.format_learning_rate)
    format_step = 0
    while not tracker.is_exhausted():
        for row in examples:
            prompt = (
                "You are a C# assistant. Write only C# code.\\n\\n"
                f"### Instruction:\\n{row['instruction']}\\n\\n### Response:\\n"
            )
            text = prompt + row["response"] + tokenizer.eos_token
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_seq_length,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            encoded["labels"] = encoded["input_ids"].clone()
            loss = model(**encoded).loss
            loss.backward()
            format_opt.step()
            format_opt.zero_grad(set_to_none=True)
            format_step += 1
            if format_step % 10 == 0:
                print(f"format_step={format_step} loss={float(loss):.4f} cu={tracker.consumed_cu():.2f}")
                if maybe_checkpoint(float(loss), format_step):
                    break
        else:
            continue
        break
    save_checkpoint("latest")
else:
    print("No remaining World A budget for formatting; skip.")

print("Final World A snapshot:", tracker.snapshot())
"""
    ),
    md(
        """
## 9. Disconnect hygiene

After a checkpoint lands on Drive, stop the runtime if you are leaving.
An idle L4 still spends Compute Units. Resume later by remounting Drive and
re-running the tracker + training cells.
"""
    ),
]


WORLD_B = [
    md(
        """
# World B — Fine-tune Qwen2.5-Coder-1.5B on C# functions and xUnit tests

This notebook spends **85 Compute Units** on World B.

1. Evaluate the **zero-shot baseline at 0 CU** before any optimizer step.
2. Fine-tune `Qwen/Qwen2.5-Coder-1.5B` on the C# function / xUnit training split.
3. Default method: **QLoRA**. LoRA and full fine-tuning are configurable.
4. Save Google Drive checkpoints at **5, 15, 40, and 85 CU**.

Use the **same GPU tier** as World A (default L4 24 GB). Google AI Pro has no
background execution, so Drive checkpointing and resume are required.
"""
    ),
    md("## 1. Mount Google Drive and install dependencies"),
    code(
        """
from google.colab import drive

drive.mount("/content/drive")
"""
    ),
    code(
        """
%pip install -q transformers datasets accelerate peft bitsandbytes sentencepiece huggingface_hub
"""
    ),
    code(
        """
import os
import sys
from pathlib import Path

REPO_URL = "https://github.com/muench-develops/csharp-slm-200cu.git"
REPO_DIR = Path("/content/csharp-slm-200cu")
if not REPO_DIR.exists():
    os.system(f"git clone {REPO_URL} {REPO_DIR}")
else:
    os.system(f"git -C {REPO_DIR} pull --ff-only")
%pip install -q -e {REPO_DIR}
sys.path.insert(0, str(REPO_DIR / "src"))
"""
    ),
    md("## 2. Experiment configuration"),
    code(
        """
from dataclasses import dataclass

@dataclass
class WorldBConfig:
    world: str = "world_b"
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B"
    gpu_tier: str = "L4"  # or "A100-40GB"
    cu_per_hour: float = 1.94  # replace with the live Colab Resources panel rate
    budget_cu: float = 85.0
    seed: int = 200
    method: str = "qlora"  # "qlora", "lora", or "full"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_seq_length: int = 1024
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    logging_steps: int = 10
    max_new_tokens: int = 256
    drive_root: str = "/content/drive/MyDrive/csharp-slm-200cu/world_b"

cfg = WorldBConfig()
drive_root = Path(cfg.drive_root)
ckpt_dir = drive_root / "checkpoints"
log_path = drive_root / "budget.jsonl"
completions_dir = drive_root / "completions"
for path in (drive_root, ckpt_dir, completions_dir):
    path.mkdir(parents=True, exist_ok=True)
print(cfg)
"""
    ),
    md("## 3. Start or resume the Compute Unit tracker"),
    code(
        """
from csharp_slm_eval.budget import BudgetTracker

tracker = BudgetTracker(
    log_path=log_path,
    world=cfg.world,
    gpu_tier=cfg.gpu_tier,
    cu_per_hour=cfg.cu_per_hour,
    budget_cu=cfg.budget_cu,
)
if log_path.exists() and log_path.stat().st_size > 0:
    state = tracker.resume()
    print("Resumed World B from Drive log:", state)
else:
    tracker.start()
    print("Started World B budget tracker")
print("Next checkpoint CU:", tracker.next_checkpoint())
"""
    ),
    md("## 4. Load the C# function / xUnit training split and eval prompts"),
    code(
        """
from csharp_slm_eval.datasets import load_starter_tasks, load_training_examples

train_rows = load_training_examples(REPO_DIR / "benchmarks" / "train_csharp_functions.jsonl")
eval_tasks = load_starter_tasks(REPO_DIR / "benchmarks" / "starter_csharp_tasks.jsonl")
print(f"Train examples: {len(train_rows)}  Eval tasks: {len(eval_tasks)}")

def format_sft(instruction: str, response: str) -> str:
    return (
        "You are a C# assistant. Write only C# code.\\n\\n"
        f"### Instruction:\\n{instruction}\\n\\n### Response:\\n{response}"
    )
"""
    ),
    md(
        """
## 5. Zero-shot baseline at 0 CU

Generate one greedy completion per starter task with the untuned
`Qwen/Qwen2.5-Coder-1.5B` weights. Charge this generation to the 30 CU buffer,
not to the 85 CU World B training budget. The completions are written to Drive
for notebook 03.
"""
    ),
    code(
        """
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

set_seed(cfg.seed)
tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

zero_shot_path = completions_dir / "zero_shot_cu00.jsonl"
if not zero_shot_path.exists():
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model.eval()
    with zero_shot_path.open("w", encoding="utf-8") as handle:
        for task in eval_tasks:
            prompt = (
                "You are a C# assistant. Write only C# code.\\n\\n"
                f"### Instruction:\\n{task.prompt}\\n\\n### Response:\\n"
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)
            with torch.no_grad():
                output = base_model.generate(
                    **inputs,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            handle.write(json.dumps({"task_id": task.task_id, "completion": text}) + "\\n")
    del base_model
    torch.cuda.empty_cache()
    print("Wrote zero-shot completions to", zero_shot_path)
else:
    print("Zero-shot completions already exist:", zero_shot_path)
tracker.log(event="zero_shot_ready", extra={"path": str(zero_shot_path), "checkpoint_cu": 0})
"""
    ),
    md("## 6. Load Qwen2.5-Coder-1.5B with QLoRA, LoRA, or full fine-tuning"),
    code(
        """
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

def latest_checkpoint() -> Path | None:
    checkpoints = sorted(ckpt_dir.glob("cu-*"), key=lambda p: p.stat().st_mtime)
    return checkpoints[-1] if checkpoints else None

resume_ckpt = latest_checkpoint()
bnb_config = None
if cfg.method == "qlora":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

model = AutoModelForCausalLM.from_pretrained(
    cfg.model_id if resume_ckpt is None or cfg.method != "full" else resume_ckpt,
    quantization_config=bnb_config,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True,
)

if cfg.method in {"qlora", "lora"}:
    if cfg.method == "qlora":
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    if resume_ckpt is not None:
        from peft import PeftModel
        print("Resume requested from", resume_ckpt, "- load adapter weights if present")
        adapter_config = resume_ckpt / "adapter_config.json"
        if adapter_config.exists():
            model = PeftModel.from_pretrained(model, resume_ckpt, is_trainable=True)

print("Trainable method:", cfg.method)
"""
    ),
    md("## 7. Fine-tune until 5, 15, 40, and 85 CU checkpoints"),
    code(
        """
from torch.utils.data import Dataset, DataLoader

class SftDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        text = format_sft(row["instruction"], row["response"]) + tokenizer.eos_token
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=cfg.max_seq_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = item["input_ids"].clone()
        item["labels"][item["attention_mask"] == 0] = -100
        return item

def save_checkpoint(tag: str) -> Path:
    path = ckpt_dir / tag
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path

def maybe_checkpoint(loss_value: float | None, step: int) -> bool:
    tracker.log(event="step", loss=loss_value, step=step)
    if tracker.should_checkpoint():
        cu = tracker.next_checkpoint()
        path = save_checkpoint(f"cu-{int(cu):02d}")
        tracker.mark_checkpoint(cu, str(path))
        print(f"Saved World B checkpoint at {cu} CU -> {path}")
        return True
    if tracker.is_exhausted():
        path = save_checkpoint("cu-85-final")
        tracker.mark_checkpoint(85.0, str(path))
        return True
    return False

loader = DataLoader(SftDataset(train_rows), batch_size=cfg.per_device_batch_size, shuffle=True)
optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate)
model.train()
step = 0
accum = 0
optimizer.zero_grad(set_to_none=True)
device = next(model.parameters()).device

while not tracker.is_exhausted():
    stop = False
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = model(**batch).loss / cfg.gradient_accumulation_steps
        loss.backward()
        accum += 1
        if accum % cfg.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.logging_steps == 0:
                value = float(loss.detach().cpu()) * cfg.gradient_accumulation_steps
                print(f"step={step} loss={value:.4f} cu={tracker.consumed_cu():.2f}/{cfg.budget_cu}")
                if maybe_checkpoint(value, step):
                    stop = True
                    break
    if stop or tracker.is_exhausted():
        break

save_checkpoint("latest")
print("World B snapshot:", tracker.snapshot())
"""
    ),
    md(
        """
## 8. Disconnect hygiene

Keep the runtime open only while training. After each Drive checkpoint, you can
stop the session and resume later. Notebook 03 reads `completions/` and
`checkpoints/` from Drive.
"""
    ),
]


EVAL = [
    md(
        """
# Evaluate checkpoints and plot World A vs World B

This notebook uses the **30 CU buffer** (or CPU) to:

1. Install the **.NET SDK** in Colab.
2. Load Drive checkpoints from World A and World B.
3. Generate completions for the starter C# benchmark.
4. Run `csharp_slm_eval` (`dotnet build` Compile Rate and xUnit `dotnet test` Pass@1).
5. Write CSV/JSONL summaries and publication-ready comparison charts.

Evaluate the same GPU-tier checkpoints at **0, 5, 15, 40, and 85 CU**.
"""
    ),
    md("## 1. Mount Google Drive"),
    code(
        """
from google.colab import drive

drive.mount("/content/drive")
"""
    ),
    md("## 2. Install .NET SDK and Python dependencies"),
    code(
        """
%%bash
set -euo pipefail
if ! command -v dotnet >/dev/null 2>&1; then
    wget -q https://dot.net/v1/dotnet-install.sh -O /tmp/dotnet-install.sh
    bash /tmp/dotnet-install.sh --channel 8.0 --install-dir /usr/share/dotnet
    ln -sf /usr/share/dotnet/dotnet /usr/local/bin/dotnet
fi
dotnet --version
"""
    ),
    code(
        """
%pip install -q transformers accelerate peft bitsandbytes matplotlib
"""
    ),
    code(
        """
import os
import sys
from pathlib import Path

REPO_URL = "https://github.com/muench-develops/csharp-slm-200cu.git"
REPO_DIR = Path("/content/csharp-slm-200cu")
if not REPO_DIR.exists():
    os.system(f"git clone {REPO_URL} {REPO_DIR}")
else:
    os.system(f"git -C {REPO_DIR} pull --ff-only")
%pip install -q -e {REPO_DIR}
sys.path.insert(0, str(REPO_DIR / "src"))
"""
    ),
    md("## 3. Locate Drive artifacts"),
    code(
        """
DRIVE = Path("/content/drive/MyDrive/csharp-slm-200cu")
WORLD_A = DRIVE / "world_a"
WORLD_B = DRIVE / "world_b"
EVAL_DIR = DRIVE / "eval"
FIG_DIR = EVAL_DIR / "figures"
for path in (EVAL_DIR, FIG_DIR):
    path.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = [0, 5, 15, 40, 85]
print("World A checkpoints:", sorted((WORLD_A / "checkpoints").glob("cu-*")) if (WORLD_A / "checkpoints").exists() else [])
print("World B checkpoints:", sorted((WORLD_B / "checkpoints").glob("cu-*")) if (WORLD_B / "checkpoints").exists() else [])
"""
    ),
    md("## 4. Generate completions for each checkpoint"),
    code(
        """
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from csharp_slm_eval.datasets import load_starter_tasks

tasks = load_starter_tasks(REPO_DIR / "benchmarks" / "starter_csharp_tasks.jsonl")
MAX_NEW_TOKENS = 256

def generate_file(model_dir: Path, output_path: Path, tokenizer_dir: Path | None = None) -> None:
    if output_path.exists():
        print("Skipping existing", output_path)
        return
    tok_src = tokenizer_dir or model_dir
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            prompt = (
                "You are a C# assistant. Write only C# code.\\n\\n"
                f"### Instruction:\\n{task.prompt}\\n\\n### Response:\\n"
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            handle.write(json.dumps({"task_id": task.task_id, "completion": text}) + "\\n")
    del model
    torch.cuda.empty_cache()
    print("Wrote", output_path)

# Zero-shot baseline produced by notebook 02, or generate here if missing.
zero_shot_src = WORLD_B / "completions" / "zero_shot_cu00.jsonl"
zero_shot_dst = EVAL_DIR / "completions" / "zero_shot_cu00.jsonl"
zero_shot_dst.parent.mkdir(parents=True, exist_ok=True)
if zero_shot_src.exists() and not zero_shot_dst.exists():
    zero_shot_dst.write_text(zero_shot_src.read_text(encoding="utf-8"), encoding="utf-8")

for cu in CHECKPOINTS:
    tag = f"cu-{cu:02d}"
    world_a_ckpt = WORLD_A / "checkpoints" / tag
    world_b_ckpt = WORLD_B / "checkpoints" / tag
    if cu == 0:
        continue
    if world_a_ckpt.exists():
        generate_file(world_a_ckpt, EVAL_DIR / "completions" / f"world_a_cu{cu:02d}.jsonl")
    if world_b_ckpt.exists():
        generate_file(world_b_ckpt, EVAL_DIR / "completions" / f"world_b_cu{cu:02d}.jsonl")
"""
    ),
    md("## 5. Run csharp_slm_eval with real dotnet build / dotnet test"),
    code(
        """
import csv
import json
import subprocess

summaries = []

def evaluate_completions(world: str, cu: int, completions: Path) -> None:
    if not completions.exists():
        print("Missing completions", completions)
        return
    output = EVAL_DIR / "results" / f"{world}_cu{cu:02d}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "csharp_slm_eval", "evaluate",
        "--dataset", "starter",
        "--completions", str(completions),
        "--output", str(output),
        "--world", world,
        "--checkpoint-cu", str(cu),
        "--gpu-tier", "L4",
        "--timeout", "90",
    ]
    print(" ".join(cmd))
    subprocess.check_call(cmd)
    summary_path = output.with_name(output.stem + ".summary.json")
    summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))

evaluate_completions("zero_shot", 0, EVAL_DIR / "completions" / "zero_shot_cu00.jsonl")
for cu in CHECKPOINTS:
    if cu == 0:
        evaluate_completions("world_a", 0, EVAL_DIR / "completions" / "world_a_cu00.jsonl")
        continue
    evaluate_completions("world_a", cu, EVAL_DIR / "completions" / f"world_a_cu{cu:02d}.jsonl")
    evaluate_completions("world_b", cu, EVAL_DIR / "completions" / f"world_b_cu{cu:02d}.jsonl")

metrics_csv = EVAL_DIR / "metrics.csv"
with metrics_csv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["world", "checkpoint_cu", "compile_rate", "pass_at_1", "gpu_tier", "n_tasks"],
    )
    writer.writeheader()
    for row in summaries:
        writer.writerow(
            {
                "world": row.get("world"),
                "checkpoint_cu": row.get("checkpoint_cu"),
                "compile_rate": row.get("compile_rate"),
                "pass_at_1": row.get("pass_at_1"),
                "gpu_tier": row.get("gpu_tier"),
                "n_tasks": row.get("n_tasks"),
            }
        )
print("Wrote", metrics_csv)
"""
    ),
    md("## 6. Plot Compile Rate and Pass@1 vs Compute Units"),
    code(
        """
from csharp_slm_eval.plot_results import plot_comparison

figures = plot_comparison(EVAL_DIR / "metrics.csv", FIG_DIR)
for figure in figures:
    print(figure)
    display(figure)  # noqa: F821  Colab displays the PNG inline

metrics_jsonl = EVAL_DIR / "metrics.jsonl"
with metrics_jsonl.open("w", encoding="utf-8") as handle:
    for row in summaries:
        handle.write(json.dumps(row) + "\\n")
print("Wrote", metrics_jsonl)
"""
    ),
    md(
        """
## 7. Article artifacts

Copy these Drive files into the Medium draft:

- `eval/metrics.csv`
- `eval/metrics.jsonl`
- `eval/figures/compile_rate_vs_cu.png`
- `eval/figures/pass_at_1_vs_cu.png`
- World A / World B `budget.jsonl` logs
"""
    ),
]


def main() -> None:
    write_notebook(NOTEBOOK_DIR / "01_world_a_pretrain_from_scratch.ipynb", WORLD_A)
    write_notebook(NOTEBOOK_DIR / "02_world_b_finetune_slm.ipynb", WORLD_B)
    write_notebook(NOTEBOOK_DIR / "03_evaluate_and_plot.ipynb", EVAL)


if __name__ == "__main__":
    main()
