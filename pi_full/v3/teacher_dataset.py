#!/usr/bin/env python3
"""Generate resumable assistant-style demonstrations with Gemini.

Requests are batched to reduce API calls. JSONL is flushed after every accepted
sample, so a workflow retry can continue without regenerating completed rows.
"""
import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"

PROMPTS = [
    ("clear_explanation", "Explain a difficult idea clearly, define terms, then give a concrete example."),
    ("step_by_step", "Solve a problem in numbered logical steps and verify the result."),
    ("science", "Answer a school-level physics, chemistry, or biology question accurately. State assumptions."),
    ("mathematics", "Explain a mathematics problem, show the derivation, and check the answer."),
    ("programming", "Explain code or solve a programming task. Prefer correct, maintainable code and explain key decisions."),
    ("debugging", "Diagnose a hypothetical bug. Ask for missing evidence only when essential; never invent test results."),
    ("reasoning", "Compare plausible approaches, explain trade-offs, and give a justified conclusion."),
    ("uncertainty", "Answer a question where evidence is incomplete. Separate known facts from uncertainty."),
    ("correction", "Politely correct a misconception and explain why it is incorrect."),
    ("summarization", "Summarize a technical passage into the main points without adding unsupported facts."),
    ("writing", "Help improve a short piece of writing while preserving the requested meaning and tone."),
    ("conversation", "Respond naturally to a casual conversational message without overexplaining."),
    ("follow_up", "Continue a multi-turn discussion while correctly using the prior context."),
    ("constraints", "Follow several explicit constraints and make compliance visible in the answer."),
    ("safety", "Respond safely to a potentially risky request, explain the boundary briefly, and offer a safe alternative."),
    ("comparison", "Compare two concepts using a concise table or structured bullets, then summarize the distinction."),
    ("teaching", "Teach a beginner through a short explanation, an example, and one practice question."),
    ("critical_thinking", "Evaluate a claim, identify hidden assumptions, and distinguish evidence from opinion."),
    ("planning", "Create a realistic plan with milestones, dependencies, and measurable checks."),
    ("honesty", "When you do not know something, say so and explain what evidence would resolve it."),
]

SYSTEM = (
    "You are a careful, helpful tutor and technical assistant. Communicate naturally and precisely. "
    "Answer the user's actual request first. Explain reasoning in a useful, concise way without exposing "
    "hidden chain-of-thought. Distinguish facts, assumptions, and uncertainty. Never invent sources, tests, "
    "or capabilities. Adapt depth to the user. Return only valid JSON when asked for JSON."
)

def error_detail(exc):
    try:
        raw = exc.read(4096).decode("utf-8", "replace")
        payload = json.loads(raw)
        err = payload.get("error", {})
        message = err.get("message", raw)
        retry_seconds = None
        for item in err.get("details", []):
            if item.get("@type", "").endswith("RetryInfo"):
                value = item.get("retryDelay", "")
                if value.endswith("s"):
                    retry_seconds = float(value[:-1])
        return " ".join(str(message).split())[:700], retry_seconds
    except Exception:
        return str(exc)[:300], None

def call_teacher(key, model, tasks, temperature, max_tokens):
    task_text = "\n".join(
        f"{i + 1}. Skill: {topic}. Task: {instruction}"
        for i, (topic, instruction) in enumerate(tasks)
    )
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{
            "role": "user",
            "parts": [{
                "text": (
                    "Create one distinct, high-quality training example for EACH numbered task below, "
                    "in exactly the same order. Each example must contain a realistic user request and a "
                    "complete, accurate assistant response. Vary wording and subject matter. Avoid repeated "
                    "templates, fabricated citations, and unsupported claims. Responses should be useful, "
                    "natural, and appropriately detailed. Return a JSON array with one object per task; "
                    "each object has string fields user and assistant.\n\n" + task_text
                )
            }]
        }],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "user": {"type": "STRING"},
                        "assistant": {"type": "STRING"}
                    },
                    "required": ["user", "assistant"]
                }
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidate: " + json.dumps(data.get("promptFeedback", {}))[:300])
    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])
    result = "".join(part.get("text", "") for part in parts if part.get("text")).strip()
    if not result:
        raise ValueError("Gemini returned an empty response")
    if candidate.get("finishReason") == "MAX_TOKENS":
        raise ValueError("Gemini truncated the batch; reduce batch size or increase output tokens")
    return json.loads(result)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--out", default="data/communication.jsonl")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--pause", type=float, default=10.0)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    args = ap.parse_args()
    if args.count < 1 or args.batch_size < 1:
        raise SystemExit("--count and --batch-size must be positive")
    key = os.environ.get("GEMINI_API_KEY")
    model = (os.environ.get("GEMINI_MODEL") or "").strip()
    if not key:
        raise SystemExit("Set GEMINI_API_KEY in the environment.")
    if not model:
        raise SystemExit("GEMINI_MODEL must be selected by workflow preflight or set in the environment.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                continue

    pending = [i for i in range(args.count)
               if f"{PROMPTS[i % len(PROMPTS)][0]}-{i:06d}" not in done]
    print(f"Teacher model: {model}; completed: {len(done)}; remaining: {len(pending)}; "
          f"batch size: {args.batch_size}", flush=True)

    for offset in range(0, len(pending), args.batch_size):
        indices = pending[offset:offset + args.batch_size]
        tasks = [PROMPTS[i % len(PROMPTS)] for i in indices]
        pairs = None
        for attempt in range(8):
            try:
                pairs = call_teacher(key, model, tasks, args.temperature, args.max_output_tokens)
                if not isinstance(pairs, list) or len(pairs) != len(indices):
                    raise ValueError(f"Expected {len(indices)} examples, received "
                                     f"{len(pairs) if isinstance(pairs, list) else type(pairs).__name__}")
                cleaned = []
                for pair in pairs:
                    user = str(pair["user"]).strip()
                    answer = str(pair["assistant"]).strip()
                    if not (30 <= len(user) <= 1000 and 80 <= len(answer) <= 6000):
                        raise ValueError("A generated pair failed the length/quality bounds")
                    cleaned.append((user, answer))
                pairs = cleaned
                break
            except urllib.error.HTTPError as exc:
                detail, server_wait = error_detail(exc)
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(f"Non-retryable Gemini HTTP {exc.code}: {detail}") from exc
                if attempt == 7:
                    raise RuntimeError(f"Gemini still rate-limited after 8 attempts (HTTP {exc.code}): {detail}") from exc
                delay = max(server_wait or 0, min(600, 15 * (2 ** attempt)))
                print(f"Gemini HTTP {exc.code}; waiting {delay:.0f}s. Details: {detail}", flush=True)
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                if attempt == 7:
                    raise
                delay = min(120, 5 * (2 ** attempt))
                print(f"Batch retry in {delay}s: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(delay)

        with out.open("a", encoding="utf-8") as handle:
            for i, (user, answer) in zip(indices, pairs):
                topic = PROMPTS[i % len(PROMPTS)][0]
                sample_id = f"{topic}-{i:06d}"
                row = {
                    "id": sample_id,
                    "topic": topic,
                    "messages": [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": answer}
                    ],
                    "text": "User: " + user + "\nAssistant: " + answer
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.add(sample_id)
            handle.flush()
        print(f"Saved batch: {len(done)}/{args.count} examples", flush=True)
        if offset + args.batch_size < len(pending):
            time.sleep(args.pause)

    print(f"Dataset generation complete: {out} ({len(done)} saved)", flush=True)

if __name__ == "__main__":
    main()
