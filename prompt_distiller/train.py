"""Optional local LoRA fine-tuning of a small model on the distilled dataset.

Heavy ML dependencies (torch/transformers/peft/trl) are imported lazily so the
extraction and dataset commands work on a bare Python install. Install the
training extras first:

    pip install "prompt-distiller[train]"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class TrainConfig:
    train_file: Path
    output_dir: Path = Path("out/adapter")
    val_file: Optional[Path] = None
    # A genuinely "smallish" instruct model that fine-tunes on modest hardware.
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    epochs: float = 3.0
    learning_rate: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    max_seq_len: int = 2048
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 13


def _require_training_deps():
    try:
        import torch  # noqa: F401
        import datasets  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        import trl  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise SystemExit(
            "Local training needs extra packages. Install them with:\n"
            '    pip install "prompt-distiller[train]"\n'
            f"(missing: {exc.name})"
        )


def train_lora(cfg: TrainConfig) -> Path:
    """Fine-tune ``cfg.base_model`` with LoRA on the chat dataset."""

    _require_training_deps()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    data_files = {"train": str(cfg.train_file)}
    if cfg.val_file and Path(cfg.val_file).exists():
        data_files["validation"] = str(cfg.val_file)
    ds = load_dataset("json", data_files=data_files)

    def to_text(example):
        # Render the chat messages with the model's own chat template.
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    ds = ds.map(to_text, remove_columns=ds["train"].column_names)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    sft_config = SFTConfig(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.learning_rate,
        max_seq_length=cfg.max_seq_len,
        logging_steps=5,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        seed=cfg.seed,
        dataset_text_field="text",
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds.get("validation"),
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))
    return cfg.output_dir
