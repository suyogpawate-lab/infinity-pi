#!/usr/bin/env python3
"""Build PI15's offline ChatGPT-authored communication curriculum.

The source answers are curated, non-repetitive examples. Each is paired with
five natural instruction framings so the model learns to handle varied user
wording without depending on an external teacher API. Stage 2 adds the larger
20k-example Smol-SmolTalk conversational corpus.
"""
import argparse
import json
import runpy
from pathlib import Path

SOURCE = runpy.run_path(".github/scripts/pi15_teacher_fallback.py")["EXAMPLES"]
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
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for index, (question, answer) in enumerate(SOURCE):
            for variant, frame in enumerate(FRAMINGS):
                prompt = frame(question)
                row = {
                    "id": f"chatgpt-curriculum-{index:04d}-{variant}",
                    "source": "chatgpt_authored_curriculum",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer},
                    ],
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\\n")
                count += 1
    print(f"Built {count} ChatGPT-authored curriculum conversations from {len(SOURCE)} curated topics.")
    print(f"Dataset: {output} ({output.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
