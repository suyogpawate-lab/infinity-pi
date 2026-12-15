#!/usr/bin/env python3
"""Build an offline ChatGPT-authored PI15 communication and STEM curriculum."""
import argparse, json, runpy
from pathlib import Path

SOURCE = runpy.run_path(".github/scripts/pi15_teacher_fallback.py")["EXAMPLES"]
EXTRA = runpy.run_path(".github/scripts/pi15_curriculum_extra.py")["EXTRA"]
FRAMINGS = [
    lambda q: q,
    lambda q: "Explain this clearly, with enough detail to understand: " + q,
    lambda q: "Teach me this step by step: " + q,
    lambda q: "Give a precise answer and state any important assumptions: " + q,
    lambda q: "I am studying this. Help me understand: " + q,
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    examples = SOURCE + EXTRA
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for index, (question, answer) in enumerate(examples):
            for variant, frame in enumerate(FRAMINGS):
                row = {
                    "id": f"chatgpt-curriculum-{index:04d}-{variant}",
                    "source": "chatgpt_authored_curriculum",
                    "messages": [
                        {"role": "user", "content": frame(question)},
                        {"role": "assistant", "content": answer},
                    ],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"Built {count} conversations from {len(examples)} original ChatGPT-authored STEM and communication topics.")
    print(f"Dataset: {output} ({output.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
