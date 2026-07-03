"""Turn extracted conversations into fine-tuning examples.

Output is the widely-supported "chat" JSONL shape (one JSON object per line):

    {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}

This format is accepted directly by OpenAI fine-tuning and by TRL's
``SFTTrainer`` when using a chat template, so the same file drives both the
cloud and the local LoRA paths.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .extract import Conversation, Turn

DEFAULT_SYSTEM_PROMPT = (
    "You are a distilled coding assistant fine-tuned on the user's own Cursor "
    "sessions. Match their preferred style, conventions, and level of detail, "
    "and respond the way that has worked for them before."
)

ChatExample = Dict[str, List[Dict[str, str]]]


def _messages_from_turns(turns: Sequence[Turn], system_prompt: str) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for turn in turns:
        messages.append({"role": turn.role, "content": turn.text})
    return messages


def _prefixes_ending_in_assistant(turns: Sequence[Turn]) -> List[List[Turn]]:
    """Every conversation prefix that ends on an assistant reply.

    A prefix must start with a user turn and alternate sensibly so the model
    always has a prompt to condition on.
    """

    prefixes: List[List[Turn]] = []
    for i, turn in enumerate(turns):
        if turn.role != "assistant":
            continue
        prefix = list(turns[: i + 1])
        # Trim any leading assistant turns (no user prompt to condition on).
        while prefix and prefix[0].role != "user":
            prefix.pop(0)
        if len(prefix) >= 2:
            prefixes.append(prefix)
    return prefixes


def build_examples(
    conversations: Sequence[Conversation],
    *,
    mode: str = "conversation",
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
    min_user_chars: int = 8,
    min_assistant_chars: int = 8,
    dedupe: bool = True,
) -> List[ChatExample]:
    """Build chat-format training examples from conversations.

    mode="conversation": one example per conversation, containing every turn.
    mode="pairs":        one example per (user, assistant) adjacent pair.
    mode="context":      one example per assistant turn, with all prior context.
    """

    system_prompt = system_prompt or ""
    examples: List[ChatExample] = []
    seen: set = set()

    def add(turns: Sequence[Turn]) -> None:
        turns = list(turns)
        if not any(t.role == "user" for t in turns):
            return
        if not any(t.role == "assistant" for t in turns):
            return
        # Enforce minimum signal on the first user prompt and last assistant reply.
        first_user = next((t for t in turns if t.role == "user"), None)
        last_assistant = next((t for t in reversed(turns) if t.role == "assistant"), None)
        if first_user is None or last_assistant is None:
            return
        if len(first_user.text) < min_user_chars:
            return
        if len(last_assistant.text) < min_assistant_chars:
            return

        messages = _messages_from_turns(turns, system_prompt)
        if dedupe:
            key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
            if key in seen:
                return
            seen.add(key)
        examples.append({"messages": messages})

    for convo in conversations:
        turns = convo.turns
        if mode == "pairs":
            for i in range(len(turns) - 1):
                if turns[i].role == "user" and turns[i + 1].role == "assistant":
                    add([turns[i], turns[i + 1]])
        elif mode == "context":
            for prefix in _prefixes_ending_in_assistant(turns):
                add(prefix)
        elif mode == "conversation":
            # Trim to start at the first user turn and end at the last assistant turn.
            start = next((i for i, t in enumerate(turns) if t.role == "user"), None)
            end = next((i for i in range(len(turns) - 1, -1, -1) if turns[i].role == "assistant"), None)
            if start is not None and end is not None and end > start:
                add(turns[start : end + 1])
        else:
            raise ValueError(f"Unknown mode: {mode!r} (use pairs|context|conversation)")

    return examples


def split_examples(
    examples: Sequence[ChatExample],
    *,
    val_fraction: float = 0.1,
    seed: int = 13,
) -> Tuple[List[ChatExample], List[ChatExample]]:
    """Shuffle and split into (train, val)."""

    items = list(examples)
    rng = random.Random(seed)
    rng.shuffle(items)
    if len(items) < 10 or val_fraction <= 0:
        return items, []
    n_val = max(1, int(len(items) * val_fraction))
    return items[n_val:], items[:n_val]


def write_chat_jsonl(examples: Sequence[ChatExample], path: Path) -> int:
    """Write examples to a ``.jsonl`` file; returns the number written."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex, ensure_ascii=False))
            fh.write("\n")
    return len(examples)


def dataset_stats(examples: Sequence[ChatExample]) -> Dict[str, float]:
    """Summary statistics for a set of examples."""

    if not examples:
        return {"examples": 0}
    user_chars: List[int] = []
    assistant_chars: List[int] = []
    turn_counts: List[int] = []
    for ex in examples:
        msgs = ex["messages"]
        turn_counts.append(len(msgs))
        for m in msgs:
            if m["role"] == "user":
                user_chars.append(len(m["content"]))
            elif m["role"] == "assistant":
                assistant_chars.append(len(m["content"]))

    def avg(xs: List[int]) -> float:
        return round(sum(xs) / len(xs), 1) if xs else 0.0

    return {
        "examples": len(examples),
        "user_msgs": len(user_chars),
        "assistant_msgs": len(assistant_chars),
        "avg_msgs_per_example": avg(turn_counts),
        "avg_user_chars": avg(user_chars),
        "avg_assistant_chars": avg(assistant_chars),
    }
