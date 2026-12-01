# π Native AI — integrated experimental repository

This is a runnable research system—not a trained general assistant. It combines the A/B/C substrate prototypes, disk context, tool registry, feedback ledger, streaming corpus utilities, byte-baseline training, and adapter interfaces.

## Run

```bash
python -m pi.cli vector --address 0 --dim 16
python -m pi.cli tool calculator --args '{"expression":"(12+3)*4"}'
python -m pi.cli context add corpus.txt --root context
python -m pi.cli context search "your query" --root context
python -m pi.train text.txt --output baseline.json
python -m unittest discover -s tests
```

Install as a package with `pip install -e .`. Python 3.10+; standard library only.

## Important scope

The π digits are calculated literally to a capped decimal precision; large random-access offsets are not yet supported. The bigram model is a toy baseline. This project does **not** currently deliver 15 MB general intelligence, 100M-token semantic context, an 8 TB-trained model, full RLHF, vision or media-generation engines. Adapter contracts are provided. These are build milestones, not concealed claims.
