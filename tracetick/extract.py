"""Extract structured conversations from Cursor agent transcripts.

Cursor stores each chat as a ``.jsonl`` file where every line is one message:

    {"role": "user", "message": {"content": [{"type": "text", "text": "..."}]}}

This module walks those files, pulls out the human-readable text for each turn,
strips the system-injected wrappers (timestamps, reminders, attachments) that
Cursor adds around real user queries, and returns clean conversations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

# Roles we treat as model targets vs. inputs.
_USER_ROLES = {"user", "human"}
_ASSISTANT_ROLES = {"assistant", "ai", "model"}

# System-injected blocks that wrap the actual user text. We drop these entirely
# so the model learns from what the human really said, not Cursor's scaffolding.
_STRIP_TAGS = (
    "system_reminder",
    "timestamp",
    "attached_files",
    "system_notification",
    "open_and_recently_viewed_files",
    "agent_transcripts",
    "available_skills",
    "user_info",
)
_STRIP_PATTERNS = [
    re.compile(rf"<{tag}>.*?</{tag}>", re.DOTALL | re.IGNORECASE) for tag in _STRIP_TAGS
]
_USER_QUERY_RE = re.compile(r"<user_query>(.*?)</user_query>", re.DOTALL | re.IGNORECASE)


@dataclass
class Turn:
    """A single message in a conversation."""

    role: str  # normalized to "user" or "assistant"
    text: str


@dataclass
class Conversation:
    """An ordered sequence of turns from one transcript file."""

    source: str
    turns: List[Turn] = field(default_factory=list)

    def user_turns(self) -> List[Turn]:
        return [t for t in self.turns if t.role == "user"]


def default_transcripts_root() -> Path:
    """Best-effort location of Cursor's per-project transcript store."""

    return Path.home() / ".cursor" / "projects"


def discover_transcripts(root: Path) -> List[Path]:
    """Find every ``.jsonl`` transcript under ``root`` (file or directory)."""

    root = Path(root).expanduser()
    if root.is_file():
        return [root] if root.suffix == ".jsonl" else []
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.jsonl") if p.is_file())


def _clean_user_text(text: str) -> str:
    """Reduce a raw user message to just the human's words."""

    matches = _USER_QUERY_RE.findall(text)
    if matches:
        # Cursor wraps the genuine prompt in <user_query>; prefer it.
        text = "\n\n".join(m.strip() for m in matches)
    else:
        for pattern in _STRIP_PATTERNS:
            text = pattern.sub("", text)
    return text.strip()


def _extract_text_parts(content: object) -> str:
    """Join all ``type: text`` parts, ignoring tool calls / reasoning."""

    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    chunks: List[str] = []
    for part in content:
        if isinstance(part, str):
            chunks.append(part)
        elif isinstance(part, dict):
            ptype = part.get("type")
            if ptype in (None, "text", "output_text") and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return "\n".join(c for c in chunks if c).strip()


def _normalize_role(role: Optional[str]) -> Optional[str]:
    if not role:
        return None
    role = role.lower()
    if role in _USER_ROLES:
        return "user"
    if role in _ASSISTANT_ROLES:
        return "assistant"
    return None


def _parse_line(line: str) -> Optional[Turn]:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    role = _normalize_role(obj.get("role"))
    if role is None:
        return None

    message = obj.get("message", obj)
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        content = message.get("text") if isinstance(message, dict) else None
    text = _extract_text_parts(content)
    if not text:
        return None

    if role == "user":
        text = _clean_user_text(text)
    if not text:
        return None
    return Turn(role=role, text=text)


def _merge_adjacent(turns: List[Turn]) -> List[Turn]:
    """Collapse consecutive same-role turns into one."""

    merged: List[Turn] = []
    for turn in turns:
        if merged and merged[-1].role == turn.role:
            merged[-1] = Turn(turn.role, f"{merged[-1].text}\n\n{turn.text}")
        else:
            merged.append(turn)
    return merged


def extract_conversation(path: Path) -> Conversation:
    """Parse a single transcript file into a :class:`Conversation`."""

    turns: List[Turn] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            turn = _parse_line(line)
            if turn is not None:
                turns.append(turn)
    return Conversation(source=str(path), turns=_merge_adjacent(turns))


def extract_conversations(paths: Iterable[Path]) -> Iterator[Conversation]:
    """Yield conversations for each transcript path that has content."""

    for path in paths:
        convo = extract_conversation(path)
        if convo.turns:
            yield convo
