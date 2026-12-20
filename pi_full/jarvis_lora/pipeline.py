#!/usr/bin/env python3
"""Build a provenance-aware JARVIS corpus and fine-tune Qwen2.5-0.5B with LoRA."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent
SAFE_DOCS = ("README.md", "pi_full/README.md", "pi_full/docs/ARCHITECTURE.md",
             "pi_full/docs/ROADMAP.md", "pi_full/docs/TRAINING.md")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "models",
             "binaries", "auth", "data", "logs", "cache", "uploads", "whatsapp",
             "voice", "dist", "build", "target"}
SECRET_RE = re.compile(r"(?i)(api[_-]?key|access[_-]?token|password|secret|authorization)\s*[:=]\s*\S+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_revision(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def clean(text: str) -> str:
    text = SECRET_RE.sub("[REDACTED]", text)
    text = re.sub(r"\b[A-Za-z0-9_+/=-]{40,}\b", "[REDACTED_TOKEN]", text)
    return text.strip()


def add(rows: list[dict[str, Any]], instruction: str, answer: str, source: str, kind="grounded"):
    instruction, answer = clean(instruction), clean(answer)
    if len(instruction) < 12 or len(answer) < 20:
        return
    rows.append({
        "messages": [
            {"role": "system", "content": "You are JARVIS, a reliable assistant. Be precise, distinguish documented capabilities from unavailable runtime access, and never claim an action succeeded without a tool result."},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": answer}
        ],
        "source": source, "kind": kind
    })


def extract_python(path: Path, rows: list[dict[str, Any]], rel: str):
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except (OSError, SyntaxError, UnicodeError):
        return
    module_doc = ast.get_docstring(tree)
    if module_doc:
        add(rows, f"What is the purpose and responsibility of the JARVIS module {rel}?",
            f"According to its module documentation: {module_doc}", rel)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node)
            if not doc:
                continue
            name = node.name
            if name.startswith("_") and len(name) > 2:
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            add(rows, f"Explain the documented {kind} {name} in {rel}.",
                f"{name} is documented as follows: {doc}", rel)


def extract_embedded_jarvis(jarvis_file: Path, rows: list[dict[str, Any]]):
    """Extract embedded source strings from the current monolithic JARVIS runtime."""
    try:
        tree = ast.parse(jarvis_file.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError):
        return
    mapping = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_EMBEDDED_SOURCES":
                    mapping = node.value
                    break
    if not isinstance(mapping, ast.Dict):
        return
    for key, value in zip(mapping.keys, mapping.values):
        if not isinstance(key, ast.Constant) or not isinstance(value, (ast.Tuple, ast.List)):
            continue
        if len(value.elts) < 3 or not isinstance(value.elts[0], ast.Constant):
            continue
        module_name = str(key.value)
        embedded = value.elts[2]
        if not isinstance(embedded, ast.Constant) or not isinstance(embedded.value, str):
            continue
        # Only extract descriptive AST docstrings, never train raw source code.
        try:
            sub = ast.parse(embedded.value)
        except SyntaxError:
            continue
        doc = ast.get_docstring(sub)
        if doc:
            add(rows, f"What does the embedded JARVIS module {module_name} do?",
                f"The embedded module documentation says: {doc}", f"jarvis.py::{module_name}")
        for item in ast.walk(sub):
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                docstring = ast.get_docstring(item)
                if docstring and not item.name.startswith("_"):
                    add(rows, f"Describe {item.name} in JARVIS module {module_name}.",
                        f"{item.name}: {docstring}", f"jarvis.py::{module_name}")


def build_data(jarvis: Path, out: Path):
    if not jarvis.is_dir():
        raise SystemExit(f"JARVIS directory not found: {jarvis}")
    rows: list[dict[str, Any]] = []
    for rel in SAFE_DOCS:
        p = jarvis / rel
        if p.is_file():
            body = clean(p.read_text(encoding="utf-8", errors="replace"))
            # Chunk documentation on paragraph boundaries to keep evidence focused.
            chunks, buf = [], ""
            for para in re.split(r"\n\s*\n", body):
                if len(buf) + len(para) > 1800 and buf:
                    chunks.append(buf); buf = ""
                buf += para + "\n\n"
            if buf.strip(): chunks.append(buf.strip())
            for i, chunk in enumerate(chunks):
                add(rows, f"Answer using the JARVIS project documentation ({rel}). Summarize the relevant documented behavior.",
                    chunk, rel)
    for p in jarvis.rglob("*.py"):
        relparts = p.relative_to(jarvis).parts
        if any(x in SKIP_DIRS for x in relparts) or p.name in {".env"}:
            continue
        if p.stat().st_size > 1_500_000:
            continue
        extract_python(p, rows, p.relative_to(jarvis).as_posix())
    main = jarvis / "jarvis.py"
    if main.is_file():
        extract_embedded_jarvis(main, rows)

    # Tool-call examples are generated only from the explicit, read-oriented catalog.
    catalog = json.loads((ROOT / "tools.json").read_text(encoding="utf-8"))
    for spec in catalog["tools"]:
        name, desc = spec["name"], spec["description"]
        example_args = {
            "jarvis_system_status": {"service": "whatsapp"},
            "jarvis_search": {"query": "JARVIS full-duplex voice architecture", "source": "knowledge"},
            "jarvis_memory_search": {"query": "current project configuration"},
            "jarvis_file_read": {"path": "README.md", "start_line": 1, "end_line": 40},
            "jarvis_job_status": {"job_id": "example-job-id"}
        }.get(name, {})
        payload = {"name": name, "arguments": example_args}
        rows.append({
            "messages": [
                {"role": "system", "content": "You are JARVIS. Select a tool only when required. Tool calls are proposals; do not claim success until a tool result is returned."},
                {"role": "user", "content": f"{desc} Check the relevant information now."},
                {"role": "assistant", "content": json.dumps({"tool_call": payload}, ensure_ascii=False)}
            ],
            "source": "tools.json", "kind": "tool_routing_synthetic"
        })
    # Stable de-duplication and split.
    unique = {}
    for row in rows:
        key = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False)
        unique.setdefault(key, row)
    rows = list(unique.values())
    random.Random(20261220).shuffle(rows)
    if len(rows) < 20:
        raise SystemExit(f"Only {len(rows)} examples found; inspect JARVIS source/docs before training.")
    split = max(1, int(len(rows) * 0.92))
    train, valid = rows[:split], rows[split:]
    out.mkdir(parents=True, exist_ok=True)
    for name, subset in (("train.jsonl", train), ("validation.jsonl", valid)):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in subset), encoding="utf-8")
    manifest = {
        "base_model": MODEL_ID, "jarvis_revision": git_revision(jarvis),
        "generated_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "examples": len(rows), "train_examples": len(train), "validation_examples": len(valid),
        "kinds": {k: sum(x["kind"] == k for x in rows) for k in sorted({x["kind"] for x in rows})},
        "warning": "AST/docstring and documentation-derived SFT; review all samples. Tool routing examples are synthetic."
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def train(args):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    # GitHub-hosted standard runners are CPU-only. CPU mode is intentionally
    # conservative and suitable only for small experimental runs.
    use_cuda = torch.cuda.is_available() and not args.force_cpu
    if args.cpu_threads > 0 and not use_cuda:
        torch.set_num_threads(args.cpu_threads)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=dtype, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
    data = load_dataset("json", data_files={"train": args.data, "validation": args.eval_data})
    def render(batch):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in batch["messages"]]
        return {"text": texts}
    data = data.map(render, batched=True)
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    cfg = SFTConfig(
        output_dir=args.output, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=2, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_ratio=0.05, weight_decay=0.01,
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, max_length=args.max_length, packing=False,
        dataset_text_field="text",
        bf16=bool(use_cuda and torch.cuda.is_bf16_supported()),
        fp16=bool(use_cuda and not torch.cuda.is_bf16_supported()),
        use_cpu=not use_cuda, report_to="none",
        gradient_checkpointing=True, save_total_limit=2
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=data["train"],
                         eval_dataset=data["validation"], peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    print(f"Saved LoRA adapter: {args.output}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-data")
    b.add_argument("--jarvis-dir", type=Path, required=True)
    b.add_argument("--output", type=Path, default=ROOT / "data")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--eval-data", required=True)
    t.add_argument("--output", required=True); t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=2); t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--max-length", type=int, default=1024); t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=int, default=32); t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--force-cpu", action="store_true",
                   help="Force CPU training even if CUDA is available.")
    t.add_argument("--cpu-threads", type=int, default=2,
                   help="CPU thread count for CPU-only training; 0 leaves the PyTorch default.")
    args = p.parse_args()
    if args.command == "build-data": build_data(args.jarvis_dir.resolve(), args.output.resolve())
    else: train(args)

if __name__ == "__main__":
    main()
