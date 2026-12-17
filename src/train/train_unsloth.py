"""T4-safe Unsloth QLoRA. Loss is masked to the assistant tool-call tokens."""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from src.adapters import adapter_for, load_model_registry
from src.adapters.base import ModelSpec
from src.spec.tools_schema import get_scoped_tools


def load_train_config(path: str | Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("train config must be a mapping")
    return raw


def response_markers(spec: ModelSpec) -> tuple[str, str]:
    """Instruction and response prefixes used by Unsloth ``train_on_responses_only``."""
    if spec.adapter == "gemma":
        return "<start_of_turn>user\n", "<start_of_turn>model\n"
    if spec.prefill_empty_think and not spec.enable_thinking:
        return "<|im_start|>user\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return "<|im_start|>user\n", "<|im_start|>assistant\n"


def format_training_sample(
    row: dict[str, Any],
    spec: ModelSpec,
    tokenizer: object | None = None,
) -> str:
    """Render one training row using the exact inference adapter & scoped tools."""
    adapter = adapter_for(spec, tokenizer)
    scoped_source = str(row.get("user_text") or row["user"])
    tools = get_scoped_tools(scoped_source)
    messages = [
        {"role": "system", "content": str(row["system"])},
        {"role": "user", "content": str(row["user"])},
    ]
    prompt_prefix = adapter.format_messages(messages, tools)
    assistant_body = adapter.render_assistant(str(row["tool_name"]), dict(row["arguments"]))
    turn_end = "<end_of_turn>\n" if spec.adapter == "gemma" else "<|im_end|>\n"
    return f"{prompt_prefix}{assistant_body}{turn_end}"


def rows_to_texts(
    rows: list[dict[str, Any]],
    spec: ModelSpec,
    tokenizer: object | None = None,
) -> list[dict[str, str]]:
    return [{"text": format_training_sample(row, spec, tokenizer)} for row in rows]


def rows_to_messages(rows: list[dict[str, Any]], spec: ModelSpec) -> list[dict[str, Any]]:
    adapter = adapter_for(spec)
    formatted: list[dict[str, Any]] = []
    for row in rows:
        assistant = adapter.render_assistant(str(row["tool_name"]), dict(row["arguments"]))
        formatted.append(
            {
                "messages": [
                    {"role": "system", "content": row["system"]},
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    return formatted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune a registry model on the gated tool-call set.")
    parser.add_argument("--config", default="configs/train_qlora.yaml")
    parser.add_argument("--model", default=None, help="Registry key. Overrides the config model.")
    parser.add_argument("--output-dir", default=None, help="Overrides the config output_dir.")
    parser.add_argument("--registry", default="configs/models.yaml")
    args = parser.parse_args(argv)
    config = load_train_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    model_key = str(args.model or config["model"])
    _defaults, registry = load_model_registry(args.registry)
    if model_key not in registry:
        raise SystemExit(f"Unknown model {model_key}")
    spec = registry[model_key]
    _train(config, spec)
    return 0


def _warmup_kwargs(config_cls: type, ratio: float) -> dict[str, Any]:
    """Map the yaml warmup ratio onto whatever this transformers build accepts.

    Transformers 5.15 removed ``warmup_ratio``. A float ``warmup_steps`` in
    ``[0, 1)`` is the ratio of optimizer steps.
    """
    params = inspect.signature(config_cls.__init__).parameters
    if "warmup_ratio" in params:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def _eval_kwargs(config_cls: type, config: dict[str, Any]) -> dict[str, Any]:
    """Keep epoch-end evaluation at batch size 1 without retaining full logits."""
    params = inspect.signature(config_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "eval_strategy": "epoch",
        "per_device_eval_batch_size": int(
            config.get("per_device_eval_batch_size", config["per_device_train_batch_size"])
        ),
    }
    if "eval_accumulation_steps" in params:
        kwargs["eval_accumulation_steps"] = int(config.get("eval_accumulation_steps", 1))
    if "prediction_loss_only" in params:
        kwargs["prediction_loss_only"] = True
    return kwargs


def _train(config: dict[str, Any], spec: ModelSpec) -> None:
    # Unsloth must be imported before trl or its patches do not apply.
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset, load_dataset
    from trl import SFTConfig, SFTTrainer

    max_seq_length = int(config["max_seq_length"])
    print(f"Loading 4-bit base model {spec.repo_id} (max_seq_length={max_seq_length})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=spec.repo_id,
        max_seq_length=max_seq_length,
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        dtype=None,
    )
    print(f"Attaching QLoRA adapter (r={config['lora_r']}, alpha={config['lora_alpha']})...", flush=True)
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["target_modules"]),
        use_gradient_checkpointing=config.get("use_gradient_checkpointing", "unsloth"),
        random_state=int(config.get("seed", 42)),
    )
    print(f"Formatting and checking token lengths for train split ({config['train_path']})...", flush=True)
    train_raw = load_dataset("json", data_files=str(config["train_path"]), split="train")
    train_texts = rows_to_texts([dict(row) for row in train_raw], spec, tokenizer)
    train_texts, dropped_train, train_lengths = _filter_by_length(train_texts, tokenizer, max_seq_length)
    _report_lengths("train", train_lengths, dropped_train, max_seq_length)
    text_dataset = Dataset.from_list(train_texts)

    eval_dataset = None
    val_path = config.get("val_path")
    if val_path and Path(str(val_path)).exists() and Path(str(val_path)).stat().st_size > 0:
        print(f"Formatting and checking token lengths for val split ({val_path})...", flush=True)
        val_raw = load_dataset("json", data_files=str(val_path), split="train")
        val_texts = rows_to_texts([dict(row) for row in val_raw], spec, tokenizer)
        val_texts, dropped_val, val_lengths = _filter_by_length(val_texts, tokenizer, max_seq_length)
        _report_lengths("val", val_lengths, dropped_val, max_seq_length)
        if val_texts:
            eval_dataset = Dataset.from_list(val_texts)

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(config.get("output_dir", "outputs/qlora")),
        "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
        "num_train_epochs": int(config["num_train_epochs"]),
        "learning_rate": float(config["learning_rate"]),
        "lr_scheduler_type": str(config["lr_scheduler_type"]),
        "optim": str(config["optim"]),
        "weight_decay": float(config.get("weight_decay", 0.0)),
        "logging_steps": int(config.get("logging_steps", 10)),
        "save_steps": int(config.get("save_steps", 100)),
        "seed": int(config.get("seed", 42)),
        "max_seq_length": max_seq_length,
        "dataset_text_field": "text",
        "report_to": "none",
    }
    sft_kwargs.update(_warmup_kwargs(SFTConfig, float(config.get("warmup_ratio", 0.0))))
    sft_params = inspect.signature(SFTConfig.__init__).parameters
    if "logging_first_step" in sft_params:
        sft_kwargs["logging_first_step"] = True
    if config.get("save_total_limit") is not None and "save_total_limit" in sft_params:
        sft_kwargs["save_total_limit"] = int(config["save_total_limit"])
    if eval_dataset is not None:
        sft_kwargs.update(_eval_kwargs(SFTConfig, config))
    print("Initializing SFTTrainer and tokenizing dataset...", flush=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=text_dataset,
        eval_dataset=eval_dataset,
        args=SFTConfig(**sft_kwargs),
    )
    if config.get("train_on_responses_only", True):
        instruction_part, response_part = response_markers(spec)
        print("Masking loss to assistant tool-call responses...", flush=True)
        trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part,
            response_part=response_part,
        )
    print(
        f"Starting training on {len(text_dataset)} train samples"
        + (f" and {len(eval_dataset)} val samples" if eval_dataset is not None else "")
        + f" for {config['num_train_epochs']} epochs...",
        flush=True,
    )
    trainer.train()
    output = Path(str(config.get("output_dir", "outputs/qlora")))
    output.mkdir(parents=True, exist_ok=True)
    print(f"Saving LoRA adapter and tokenizer to {output / 'lora'}...", flush=True)
    model.save_pretrained(output / "lora")
    tokenizer.save_pretrained(output / "lora")


def _token_length(tokenizer: object, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)  # type: ignore[operator]
    ids = encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    # A batch of one sequence comes back nested. Do not unwrap a flat id list.
    if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def _report_lengths(split: str, lengths: list[int], dropped: int, max_seq_length: int) -> None:
    if not lengths:
        raise SystemExit(f"No {split} samples to train on.")
    ordered = sorted(lengths)
    median = ordered[len(ordered) // 2]
    print(
        f"{split} tokens: min={ordered[0]} median={median} max={ordered[-1]} "
        f"limit={max_seq_length} dropped={dropped}/{len(lengths)}",
        flush=True,
    )
    kept = len(lengths) - dropped
    if kept == 0 or dropped / len(lengths) > 0.05:
        raise SystemExit(
            f"Dropped {dropped} of {len(lengths)} {split} samples over max_seq_length={max_seq_length}. "
            f"The longest is {ordered[-1]} tokens. Set max_seq_length above that in configs/train_qlora.yaml."
        )


def _filter_by_length(
    rows: list[dict[str, str]],
    tokenizer: object,
    max_seq_length: int,
) -> tuple[list[dict[str, str]], int, list[int]]:
    kept: list[dict[str, str]] = []
    lengths: list[int] = []
    dropped = 0
    for item in rows:
        length = _token_length(tokenizer, item["text"])
        lengths.append(length)
        if length <= max_seq_length:
            kept.append(item)
        else:
            dropped += 1
    return kept, dropped, lengths


if __name__ == "__main__":
    raise SystemExit(main())
