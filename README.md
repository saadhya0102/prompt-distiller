# Prompt Distiller

- **Mines your own Cursor agent transcripts** and turns them into a clean, chat-format fine-tuning dataset (system + user + assistant turns), stripping out the timestamps, reminders, and attachments Cursor injects around your real prompts.
- **Distills that dataset into a small model** with a one-command local LoRA fine-tune (or exports the exact same JSONL for OpenAI fine-tuning), so the model learns your conventions, style, and the answers that have worked for you before.

## How it works

```
~/.cursor/projects/**/agent-transcripts/*.jsonl   (your chats)
        │  extract   → strip Cursor scaffolding, keep human text + replies
        ▼
   conversations                                   (structured turns)
        │  build     → chat-format examples + train/val split
        ▼
   data/train.jsonl, data/val.jsonl                (portable dataset)
        │  train     → LoRA fine-tune a small instruct model
        ▼
   out/adapter/                                     (your distilled model)
```

Extraction and dataset building use **only the Python standard library**. The
training step is optional and pulls in `torch`/`transformers`/`peft`/`trl`.

## Install

```bash
pip install -e .            # core: extract + build
pip install -e ".[train]"   # add local LoRA fine-tuning
```

Requires Python 3.9+.

## Quick start

```bash
# 1. Build a dataset from every Cursor transcript on this machine
prompt-distiller build --out data

# ...or point it at a specific folder / file (e.g. the bundled sample)
prompt-distiller build --transcripts-dir examples --out data --mode pairs

# 2. Inspect what you got
prompt-distiller stats data/train.jsonl

# 3a. Fine-tune a small model locally with LoRA
prompt-distiller train --train-file data/train.jsonl --val-file data/val.jsonl

# 3b. ...or fine-tune with OpenAI using the same file
openai api fine_tuning.jobs.create -t data/train.jsonl -m gpt-4o-mini-2024-07-18
```

## Commands

| Command   | What it does |
|-----------|--------------|
| `extract` | Parse transcripts into `conversations.jsonl` for inspection. |
| `build`   | Produce `train.jsonl` / `val.jsonl` in chat format. |
| `stats`   | Print counts and average lengths for a dataset. |
| `train`   | LoRA fine-tune a small instruct model (needs `[train]` extras). |

### Dataset modes (`build --mode`)

- `conversation` (default) — one example per full chat.
- `context` — one example per assistant reply, with all prior turns as context.
- `pairs` — one example per adjacent (user, assistant) pair; good for tiny models.

## Privacy

Your transcripts and generated datasets never leave your machine and are
git-ignored by default (`data/`, `out/`, `*.jsonl` except `examples/`). Only the
tool's source code is meant to be committed. Review `data/train.jsonl` before
sending it to any hosted fine-tuning service.

## License

MIT
