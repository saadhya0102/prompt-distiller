"""Prompt Distiller.

Extract Cursor agent transcripts, turn them into a fine-tuning dataset, and
optionally distill them into a small local model via LoRA.
"""

__version__ = "0.1.0"

from .extract import Conversation, Turn, discover_transcripts, extract_conversations
from .dataset import build_examples, write_chat_jsonl

__all__ = [
    "Conversation",
    "Turn",
    "discover_transcripts",
    "extract_conversations",
    "build_examples",
    "write_chat_jsonl",
    "__version__",
]
