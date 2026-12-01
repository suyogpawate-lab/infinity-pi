# Data, training, and feedback roadmap

1. Corpus manifest: paths, byte counts, SHA-256, streaming file discovery.
2. Streaming ingestion: never load the full corpus in RAM; deduplicate, normalize, license/provenance audit, and document splits.
3. 8 TB is a data-storage/throughput challenge, not a requirement that the CPU load 8 TB at once. Begin with a small legally usable subset and measure.
4. Baseline: byte bigram model, for end-to-end validation only.
5. Neural stage: tokenizer, compact causal Transformer, π-derived initialization compared against standard initialization using matched seeds/data/compute; training and evaluation checkpoints.
6. SFT: curated demonstrations; held-out validation and contamination checks.
7. Preferences: ledger records chosen/rejected, source, verification. Keep human/verified preference data separate from synthetic self-critique.
8. RLHF: reward model or preference model, policy optimization (e.g. PPO) requires substantial engineering and stable training; DPO is an alternative offline preference optimization and is not online RLHF. Implement only after supervised baseline and safety/evaluation set.
9. Autonomous loop: propose examples -> independent verifier / human sampling -> dataset versioning -> train candidate -> regression, safety and capability tests -> explicit checkpoint promotion. Never self-promote based only on its own judge.
10. 15 MB target: measure RSS of a native core separately from model weights, context cache, adapters and OS. A useful expert model is not realistically resident in 15 MB; this core can orchestrate tools/adapters and external storage.
