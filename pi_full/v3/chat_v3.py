#!/usr/bin/env python3
"""PI15 v3 chat with a pretrained base, LoRA adapter and persistent SQLite memory."""
import argparse, re, sqlite3
from datetime import datetime, timezone
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("You are PI15, a helpful, accurate and natural conversational assistant. "
         "Answer the user's request directly. Explain clearly, adapt to the user's level, "
         "and be honest about uncertainty. Do not invent facts or claim actions you did not perform.")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
 id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
 role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL,
 created_at TEXT NOT NULL, FOREIGN KEY(session_id) REFERENCES sessions(id));
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(content, content='messages', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
 INSERT INTO messages_fts(rowid,content) VALUES(new.id,new.content); END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
 INSERT INTO messages_fts(messages_fts,rowid,content) VALUES('delete',old.id,old.content); END;
CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT,content TEXT NOT NULL,created_at TEXT NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(content, content='memories', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
 INSERT INTO memories_fts(rowid,content) VALUES(new.id,new.content); END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
 INSERT INTO memories_fts(memories_fts,rowid,content) VALUES('delete',old.id,old.content); END;
"""

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def terms(text):
    words=re.findall(r"[\\w]{3,}",text.lower(),flags=re.UNICODE)[:12]
    return " OR ".join('"'+w.replace('"','""')+'"' for w in dict.fromkeys(words))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-model",default="HuggingFaceTB/SmolLM2-360M-Instruct")
    p.add_argument("--adapter",default="output/pi15-v3-instruct/adapter")
    p.add_argument("--db",default=str(Path.home()/".pi15-v3"/"memory.sqlite3"))
    p.add_argument("--session",default=None)
    p.add_argument("--max-new-tokens",type=int,default=160)
    p.add_argument("--memory-results",type=int,default=5)
    a=p.parse_args()
    if not (Path(a.adapter)/"adapter_config.json").exists():
        raise SystemExit(f"LoRA adapter not found: {a.adapter}. Complete training first.")
    tok=AutoTokenizer.from_pretrained(a.adapter,use_fast=True)
    tok.truncation_side="left"  # preserve the newest user turn and chat-generation suffix
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    base=AutoModelForCausalLM.from_pretrained(a.base_model,torch_dtype=dtype)
    model=PeftModel.from_pretrained(base,a.adapter)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    ctx=int(getattr(model.config,"max_position_embeddings",getattr(model.config,"n_positions",2048)))
    max_new=max(16,min(a.max_new_tokens,ctx//3))

    dbpath=Path(a.db); dbpath.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(dbpath); db.execute("PRAGMA foreign_keys=ON"); db.executescript(SCHEMA)
    session=a.session or "chat-"+datetime.now().strftime("%Y%m%d-%H%M%S")
    db.execute("INSERT OR IGNORE INTO sessions(id,created_at) VALUES (?,?)",(session,now())); db.commit()
    print(f"PI15 v3 | base={a.base_model} | session={session} | memory={dbpath.resolve()}")
    print("Commands: :remember <fact>, :memories, :forget <id>, :new, :quit")

    while True:
        try: user=input("\nYou: ").strip()
        except (EOFError,KeyboardInterrupt):
            print("\nSession saved."); break
        if not user: continue
        if user in (":quit",":exit"):
            print("Session saved."); break
        if user==":new":
            session="chat-"+datetime.now().strftime("%Y%m%d-%H%M%S")
            db.execute("INSERT OR IGNORE INTO sessions(id,created_at) VALUES (?,?)",(session,now())); db.commit()
            print(f"Started {session}; saved memory remains available."); continue
        if user.startswith(":remember "):
            fact=user[len(":remember "):].strip()
            if fact:
                cur=db.execute("INSERT INTO memories(content,created_at) VALUES (?,?)",(fact,now())); db.commit()
                print(f"Saved memory #{cur.lastrowid}.")
            continue
        if user==":memories":
            for mid,content,created in db.execute("SELECT id,content,created_at FROM memories ORDER BY id DESC LIMIT 30"):
                print(f"[{mid}] {content} ({created})")
            continue
        if user.startswith(":forget "):
            try:
                mid=int(user.split(maxsplit=1)[1]); db.execute("DELETE FROM memories WHERE id=?",(mid,)); db.commit()
                print(f"Deleted explicit memory #{mid} if it existed.")
            except (ValueError,IndexError): print("Usage: :forget <memory-id>")
            continue

        match=terms(user); memories=[]; past=[]
        if match:
            memories=db.execute("SELECT m.id,m.content FROM memories_fts f JOIN memories m ON m.id=f.rowid WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?",(match,a.memory_results)).fetchall()
            past=db.execute("SELECT x.role,x.content FROM messages_fts f JOIN messages x ON x.id=f.rowid WHERE messages_fts MATCH ? AND x.session_id<>? ORDER BY bm25(messages_fts),x.id DESC LIMIT ?",(match,session,a.memory_results)).fetchall()
        recent=db.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 8",(session,)).fetchall()[::-1]
        msgs=[{"role":"system","content":SYSTEM}]
        context=[]
        if memories: context.append("Relevant saved facts (reference only):\n"+"\n".join("- "+x[1] for x in memories))
        if past: context.append("Relevant excerpts from earlier chats (reference only):\n"+"\n".join(r.capitalize()+": "+t for r,t in past))
        if context: msgs.append({"role":"system","content":"\n\n".join(context)})
        msgs.extend({"role":r,"content":t} for r,t in recent)
        msgs.append({"role":"user","content":user})
        prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        inputs=tok(prompt,return_tensors="pt",truncation=True,max_length=max(64,ctx-max_new)).to(device)
        with torch.inference_mode():
            out=model.generate(**inputs,max_new_tokens=max_new,do_sample=True,temperature=0.7,
                top_p=0.9,repetition_penalty=1.08,eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id or tok.eos_token_id)
        answer=tok.decode(out[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        if not answer: answer="I couldn't produce a response; please try again."
        print("\nPI15: "+answer)
        stamp=now()
        db.execute("INSERT INTO messages(session_id,role,content,created_at) VALUES (?,?,?,?)",(session,"user",user,stamp))
        db.execute("INSERT INTO messages(session_id,role,content,created_at) VALUES (?,?,?,?)",(session,"assistant",answer,stamp)); db.commit()
    db.close()

if __name__=="__main__": main()
