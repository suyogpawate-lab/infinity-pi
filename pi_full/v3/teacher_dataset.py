#!/usr/bin/env python3
"""Generate an assistant-style SFT corpus from an OpenAI-compatible teacher API.

Requires TEACHER_API_KEY. Optional: TEACHER_BASE_URL, TEACHER_MODEL.
Writes JSONL incrementally so interrupted runs can be resumed safely.
"""
import argparse, json, os, time, urllib.request, urllib.error
from pathlib import Path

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

def call_teacher(base, key, model, messages, temperature):
    url=base.rstrip("/")+"/chat/completions"
    body=json.dumps({"model":model,"messages":messages,"temperature":temperature,
                     "max_tokens":700}).encode()
    req=urllib.request.Request(url, data=body, headers={
        "Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data=json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--count",type=int,default=500)
    ap.add_argument("--out",default="data/communication.jsonl")
    ap.add_argument("--temperature",type=float,default=0.65)
    ap.add_argument("--pause",type=float,default=0.15)
    args=ap.parse_args()
    key=os.environ.get("TEACHER_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key: raise SystemExit("Set TEACHER_API_KEY (or GROQ_API_KEY) in the environment.")
    base=os.environ.get("TEACHER_BASE_URL") or "https://api.groq.com/openai/v1"
    model=os.environ.get("TEACHER_MODEL") or "llama-3.3-70b-versatile"
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    done=set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try: done.add(json.loads(line)["id"])
            except (ValueError,KeyError): continue
    for i in range(args.count):
        topic, instruction=PROMPTS[i%len(PROMPTS)]
        sample_id=f"{topic}-{i:06d}"
        if sample_id in done: continue
        user_text="Create a realistic, varied user request that tests this communication skill: "+instruction+" Return JSON only with string keys user and assistant; user is the request and assistant is the complete answer."
        messages=[
          {"role":"system","content":"You are a careful, helpful tutor and technical assistant. Communicate naturally and precisely. Answer the user's actual request first. Explain reasoning in a useful, concise way without exposing hidden chain-of-thought. Distinguish facts, assumptions, and uncertainty. Never invent sources, tests, or capabilities. Adapt depth to the user."},
          {"role":"user","content":user_text}
        ]
        for attempt in range(5):
            try:
                raw=call_teacher(base,key,model,messages,args.temperature).strip()
                if raw.startswith("```"):
                    raw=raw.split("\n",1)[-1].rsplit("```",1)[0].strip()
                pair=json.loads(raw)
                user=pair["user"].strip()
                answer=pair["assistant"].strip()
                if not (30<=len(user)<=1000 and 80<=len(answer)<=6000): raise ValueError("teacher pair length outside quality bounds")
                row={"id":sample_id,"topic":topic,"messages":[
                    {"role":"user","content":user},
                    {"role":"assistant","content":answer}],
                    "text":"User: "+user+"\nAssistant: "+answer}
                with out.open("a",encoding="utf-8") as f:
                    f.write(json.dumps(row,ensure_ascii=False)+"\n"); f.flush()
                print(f"[{i+1}/{args.count}] saved {sample_id}",flush=True)
                break
            except (urllib.error.URLError,urllib.error.HTTPError,KeyError,ValueError,TimeoutError) as e:
                if attempt==4: raise
                print(f"retry {sample_id}: {e}",flush=True); time.sleep(2**attempt)
        time.sleep(args.pause)
    print(f"Dataset generation complete: {out}",flush=True)

if __name__=="__main__": main()
