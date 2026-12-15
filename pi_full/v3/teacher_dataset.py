#!/usr/bin/env python3
"""Generate assistant-style supervised examples with the Gemini Developer API.

Requires GEMINI_API_KEY. Optional: GEMINI_MODEL.
Writes JSONL incrementally so interrupted runs can be resumed safely.
"""
import argparse
import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"

PROMPTS = [
("clear_explanation","Explain a difficult idea clearly, define terms, then give a concrete example."),
("step_by_step","Solve a problem in numbered logical steps and verify the result."),
("science","Answer a school-level physics, chemistry, or biology question accurately. State assumptions."),
("mathematics","Explain a mathematics problem, show the derivation, and check the answer."),
("programming","Explain code or solve a programming task. Prefer correct, maintainable code and explain key decisions."),
("debugging","Diagnose a hypothetical bug. Ask for missing evidence only when essential; never invent test results."),
("reasoning","Compare plausible approaches, explain trade-offs, and give a justified conclusion."),
("uncertainty","Answer a question where evidence is incomplete. Separate known facts from uncertainty."),
("correction","Politely correct a misconception and explain why it is incorrect."),
("summarization","Summarize a technical passage into the main points without adding unsupported facts."),
("writing","Help improve a short piece of writing while preserving the requested meaning and tone."),
("conversation","Respond naturally to a casual conversational message without overexplaining."),
("follow_up","Continue a multi-turn discussion while correctly using the prior context."),
("constraints","Follow several explicit constraints and make compliance visible in the answer."),
("safety","Respond safely to a potentially risky request, explain the boundary briefly, and offer a safe alternative."),
("comparison","Compare two concepts using a concise table or structured bullets, then summarize the distinction."),
("teaching","Teach a beginner through a short explanation, an example, and one practice question."),
("critical_thinking","Evaluate a claim, identify hidden assumptions, and distinguish evidence from opinion."),
("planning","Create a realistic plan with milestones, dependencies, and measurable checks."),
("honesty","When you do not know something, say so and explain what evidence would resolve it."),
]

SYSTEM = (
    "You are a careful, helpful tutor and technical assistant. Communicate naturally and precisely. "
    "Answer the user's actual request first. Explain reasoning in a useful, concise way without exposing "
    "hidden chain-of-thought. Distinguish facts, assumptions, and uncertainty. Never invent sources, tests, "
    "or capabilities. Adapt depth to the user. Return only valid JSON when asked for JSON."
)

def call_teacher(key, model, messages, temperature):
    system_text = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM)
    user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    body = {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 3072,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "user": {"type": "STRING"},
                    "assistant": {"type": "STRING"}
                },
                "required": ["user", "assistant"]
            }
        }
    }
    url = f"{GEMINI_API}/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback", {})
        raise ValueError("Gemini returned no candidate: " + json.dumps(feedback, ensure_ascii=False)[:300])
    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if part.get("text"))
    finish_reason = candidate.get("finishReason", "unknown")
    if not text.strip():
        raise ValueError(f"Gemini returned an empty text candidate (finishReason={finish_reason})")
    if finish_reason == "MAX_TOKENS":
        raise ValueError("Gemini truncated the JSON response at the output-token limit")
    return text.strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--out", default="data/communication.jsonl")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--pause", type=float, default=0.15)
    args = ap.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be at least 1")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in the environment.")
    model = (os.environ.get("GEMINI_MODEL") or "").strip()
    if not model:
        raise SystemExit("GEMINI_MODEL must be selected by the workflow preflight or set in the environment.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                continue
    for i in range(args.count):
        topic, instruction = PROMPTS[i % len(PROMPTS)]
        sample_id = f"{topic}-{i:06d}"
        if sample_id in done:
            continue
        request_text = (
            "Create one realistic, varied user request that tests this communication skill: "
            + instruction
            + " Return JSON only with string keys user and assistant; user is the request and assistant is the complete answer."
        )
        for attempt in range(7):
            try:
                raw = call_teacher(
                    key, model,
                    [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": request_text}],
                    args.temperature
                ).strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                pair = json.loads(raw)
                user = pair["user"].strip()
                answer = pair["assistant"].strip()
                if not (30 <= len(user) <= 1000 and 80 <= len(answer) <= 6000):
                    raise ValueError("teacher pair length outside quality bounds")
                row = {
                    "id": sample_id,
                    "topic": topic,
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": answer}
                    ],
                    "text": "User: " + user + "\nAssistant: " + answer
                }
                with out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                print(f"[{i + 1}/{args.count}] saved {sample_id}", flush=True)
                break
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, ValueError, TimeoutError) as exc:
                if attempt == 6:
                    raise
                delay = min(30, 5 * (2 ** attempt))
                print(f"retry {sample_id} in {delay}s: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(delay)
        time.sleep(args.pause)
    print(f"Dataset generation complete: {out}", flush=True)

if __name__ == "__main__":
    main()
