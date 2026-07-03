"""Command-line interface for Prompt Distiller."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .dataset import (
    DEFAULT_SYSTEM_PROMPT,
    build_examples,
    dataset_stats,
    split_examples,
    write_chat_jsonl,
)
from .extract import (
    default_transcripts_root,
    discover_transcripts,
    extract_conversations,
)


def _resolve_transcripts(arg: Optional[str]) -> Path:
    return Path(arg).expanduser() if arg else default_transcripts_root()


def _print_stats(label: str, examples) -> None:
    stats = dataset_stats(examples)
    print(f"  {label}: " + ", ".join(f"{k}={v}" for k, v in stats.items()))


def cmd_extract(args: argparse.Namespace) -> int:
    root = _resolve_transcripts(args.transcripts_dir)
    paths = discover_transcripts(root)
    if not paths:
        print(f"No .jsonl transcripts found under {root}", file=sys.stderr)
        return 1
    print(f"Found {len(paths)} transcript file(s) under {root}")
    convos = list(extract_conversations(paths))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total_turns = 0
    with out.open("w", encoding="utf-8") as fh:
        for c in convos:
            total_turns += len(c.turns)
            fh.write(json.dumps({"source": c.source, "turns": [t.__dict__ for t in c.turns]}, ensure_ascii=False))
            fh.write("\n")
    print(f"Wrote {len(convos)} conversation(s), {total_turns} turns -> {out}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    root = _resolve_transcripts(args.transcripts_dir)
    paths = discover_transcripts(root)
    if not paths:
        print(f"No .jsonl transcripts found under {root}", file=sys.stderr)
        return 1
    print(f"Found {len(paths)} transcript file(s) under {root}")

    convos = list(extract_conversations(paths))
    print(f"Parsed {len(convos)} non-empty conversation(s)")

    system_prompt = args.system_prompt if args.system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    examples = build_examples(
        convos,
        mode=args.mode,
        system_prompt=system_prompt,
        min_user_chars=args.min_user_chars,
        min_assistant_chars=args.min_assistant_chars,
        dedupe=not args.no_dedupe,
    )
    if not examples:
        print("No training examples produced. Try --mode context or lower --min-* thresholds.", file=sys.stderr)
        return 1

    train, val = split_examples(examples, val_fraction=args.val_fraction, seed=args.seed)

    out_dir = Path(args.out)
    train_path = out_dir / "train.jsonl"
    n_train = write_chat_jsonl(train, train_path)
    print(f"Built dataset (mode={args.mode}) -> {out_dir}")
    _print_stats("train", train)
    print(f"  wrote {n_train} -> {train_path}")
    if val:
        val_path = out_dir / "val.jsonl"
        n_val = write_chat_jsonl(val, val_path)
        _print_stats("val", val)
        print(f"  wrote {n_val} -> {val_path}")

    print(
        "\nNext:\n"
        f"  Local LoRA:  prompt-distiller train --train-file {train_path}\n"
        f"  OpenAI:      openai api fine_tuning.jobs.create -t {train_path} -m gpt-4o-mini-2024-07-18"
    )
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    path = Path(args.dataset)
    if not path.exists():
        print(f"No such file: {path}", file=sys.stderr)
        return 1
    examples: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    _print_stats(path.name, examples)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import TrainConfig, train_lora

    cfg = TrainConfig(
        train_file=Path(args.train_file),
        val_file=Path(args.val_file) if args.val_file else None,
        output_dir=Path(args.output_dir),
        base_model=args.base_model,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
    )
    out = train_lora(cfg)
    print(f"Saved LoRA adapter -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-distiller",
        description="Distill your Cursor agent transcripts into a fine-tuning dataset and a small model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # extract
    p_ex = sub.add_parser("extract", help="Parse transcripts into a conversations.jsonl for inspection.")
    p_ex.add_argument("--transcripts-dir", help="Root to search for .jsonl transcripts (default: ~/.cursor/projects).")
    p_ex.add_argument("--out", default="data/conversations.jsonl", help="Output path.")
    p_ex.set_defaults(func=cmd_extract)

    # build
    p_b = sub.add_parser("build", help="Build train/val chat datasets from transcripts.")
    p_b.add_argument("--transcripts-dir", help="Root to search for .jsonl transcripts (default: ~/.cursor/projects).")
    p_b.add_argument("--out", default="data", help="Output directory for train.jsonl / val.jsonl.")
    p_b.add_argument("--mode", choices=["pairs", "context", "conversation"], default="conversation",
                     help="How to slice conversations into examples.")
    p_b.add_argument("--val-fraction", type=float, default=0.1, help="Fraction held out for validation.")
    p_b.add_argument("--system-prompt", default=None, help="Override the system prompt ('' to omit).")
    p_b.add_argument("--min-user-chars", type=int, default=8, help="Drop examples whose first user turn is shorter.")
    p_b.add_argument("--min-assistant-chars", type=int, default=8, help="Drop examples whose last assistant turn is shorter.")
    p_b.add_argument("--no-dedupe", action="store_true", help="Keep duplicate examples.")
    p_b.add_argument("--seed", type=int, default=13, help="Shuffle seed for the split.")
    p_b.set_defaults(func=cmd_build)

    # stats
    p_s = sub.add_parser("stats", help="Print statistics for a built .jsonl dataset.")
    p_s.add_argument("dataset", help="Path to a chat-format .jsonl file.")
    p_s.set_defaults(func=cmd_stats)

    # train
    p_t = sub.add_parser("train", help="Fine-tune a small model with LoRA (needs the 'train' extras).")
    p_t.add_argument("--train-file", default="data/train.jsonl", help="Chat-format training file.")
    p_t.add_argument("--val-file", default="data/val.jsonl", help="Optional validation file.")
    p_t.add_argument("--output-dir", default="out/adapter", help="Where to save the LoRA adapter.")
    p_t.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B-Instruct", help="HF model id to fine-tune.")
    p_t.add_argument("--epochs", type=float, default=3.0)
    p_t.add_argument("--learning-rate", type=float, default=2e-4)
    p_t.add_argument("--batch-size", type=int, default=1)
    p_t.add_argument("--grad-accum", type=int, default=8)
    p_t.add_argument("--max-seq-len", type=int, default=2048)
    p_t.add_argument("--lora-r", type=int, default=16)
    p_t.add_argument("--lora-alpha", type=int, default=32)
    p_t.add_argument("--lora-dropout", type=float, default=0.05)
    p_t.add_argument("--seed", type=int, default=13)
    p_t.set_defaults(func=cmd_train)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
