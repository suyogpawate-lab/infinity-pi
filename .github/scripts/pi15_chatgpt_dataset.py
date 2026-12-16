#!/usr/bin/env python3
"""Build a plain-text corpus for the native PI15 byte-level RNN.

All examples are original ChatGPT-authored material in the repository's
curated seed files. No pretrained tokenizer, model, API or external teacher
is used. Multiple prompt phrasings improve coverage, but are not counted as
new independent facts.
"""
import argparse
import runpy
from pathlib import Path

BASE = runpy.run_path(".github/scripts/pi15_teacher_fallback.py")["EXAMPLES"]
EXTRA = runpy.run_path(".github/scripts/pi15_curriculum_extra.py")["EXTRA"]
FRAMINGS = (
    lambda q: q,
    lambda q: "Explain this clearly: " + q,
    lambda q: "Teach me step by step: " + q,
    lambda q: "Give a precise answer and state assumptions: " + q,
    lambda q: "I am studying this. Help me understand: " + q,
)

def clean(value):
    return " ".join(str(value).replace("\r", " ").replace("\n", " ").split())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    examples = BASE + EXTRA
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for question, answer in examples:
            for frame in FRAMINGS:
                handle.write("User: " + clean(frame(question)) +
                             " | Assistant: " + clean(answer) + "\n")
                count += 1
    print(f"Native PI15 corpus: {count} lines from {len(examples)} distinct authored topics.")
    print(f"Bytes: {output.stat().st_size:,}")
    print("No pretrained model or external teacher was used.")

if __name__ == "__main__":
    main()
