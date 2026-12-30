"""Single-GPU QLoRA experiment for item transcription on synthetic documents."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .core import parse_items, score_pair
from .images import MAX_BYTES, decode_image

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
INSTRUCTION = (
    'Return JSON in this format {"items":["first item","second item"]}. '
    'Transcribe visible item names in order. Use UNREADABLE for unclear lines. '
    'Omit headers and personal information. Never infer missing words.'
)


class Documents:
    def __init__(self, root, split):
        root = Path(root)
        self.images = (root / "images").resolve()
        records = json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        if not isinstance(records, list) or not records:
            raise ValueError("Expected a non-empty list of records")
        self.rows = []
        self.paths = set()
        for record in records:
            if (not isinstance(record, dict) or not isinstance(record.get("image"), str)
                    or not record["image"].strip() or not isinstance(record.get("items"), list)):
                raise ValueError("Each record needs an image filename and an items list")
            image = (self.images / record["image"]).resolve()
            if not image.is_relative_to(self.images) or not image.is_file():
                raise ValueError("Image missing or outside the image folder")
            if image in self.paths:
                raise ValueError("Duplicate image path within split")
            self.rows.append((image, parse_items(record["items"])))
            self.paths.add(image)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, lines = self.rows[index]
        with path.open("rb") as stream:
            image = decode_image(stream.read(MAX_BYTES + 1))
        return image, lines


def validate_splits(train, test=None):
    """Reject leakage before model loading, even when a page was renamed."""
    if test is not None and train.paths & test.paths:
        raise ValueError("Overlapping image paths between train and test")
    training_pages = set()
    for split in (train, test):
        if split is None:
            continue
        for image, _ in split:
            # Compare the actual RGB inputs, after orientation and resizing.
            key = (image.size, hashlib.sha256(image.tobytes()).digest())
            if split is train:
                training_pages.add(key)
            elif key in training_pages:
                raise ValueError("Identical image content between train and test")


def encode(processor, image, target=None):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": INSTRUCTION}
    ]}]
    if target is not None:
        text = json.dumps({"items": target}, ensure_ascii=False)
        messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=target is None)
    return processor(text=[text], images=[image], return_tensors="pt")


def collate(processor, batch):
    # Batch size one lets the prompt mask use the actual expanded image tokens.
    if len(batch) != 1:
        raise ValueError("Use per_device_train_batch_size=1")
    image, lines = batch[0]
    prefix = encode(processor, image)["input_ids"]
    full = encode(processor, image, lines)
    labels = full["input_ids"].clone()
    n = prefix.shape[1]
    if n >= labels.shape[1] or not labels[:, :n].equal(prefix):
        raise ValueError("Template mismatch. Cannot safely mask the prompt")
    labels[:, :n] = -100
    full["labels"] = labels
    return full


def evaluate(model, processor, dataset):
    import torch

    model.eval()
    totals = Counter(documents=0, invalid_json=0)
    with torch.inference_mode():
        for image, reference in dataset:
            inputs = encode(processor, image).to(model.device)
            output = model.generate(**inputs, max_new_tokens=768, do_sample=False, use_cache=True)
            raw = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            try:
                prediction = parse_items(raw)
            except ValueError:
                prediction = []
                totals["invalid_json"] += 1
            totals.update(score_pair(reference, prediction))
            totals["documents"] += 1
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--full", action="store_true", help="Run four epochs and save an adapter")
    parser.add_argument("--evaluate", action="store_true", help="Compare both models on test.json")
    parser.add_argument("--check", action="store_true", help="Only validate inputs, no model download")
    args = parser.parse_args()
    train = Documents(args.data, "train")
    test = Documents(args.data, "test") if args.evaluate else None
    validate_splits(train, test)
    if args.check:
        print(f"Validated {len(train)} training and {len(test) if test else 0} evaluation images")
        return

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration,
        Trainer, TrainingArguments, set_seed,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("The training experiment requires a compatible CUDA GPU")
    set_seed(42)
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    processor = AutoProcessor.from_pretrained(MODEL)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=dtype, attn_implementation="sdpa"
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, gradient_checkpointing_kwargs={"use_reentrant": False})
    adapter = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                         task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"])
    model = get_peft_model(base, adapter)
    settings = TrainingArguments(
        output_dir="artifacts/run", num_train_epochs=4, max_steps=-1 if args.full else 3,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=3, weight_decay=0.01,
        logging_steps=1, save_strategy="no", bf16=bf16, fp16=not bf16, optim="paged_adamw_8bit",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False, report_to="none",
    )
    trainer = Trainer(model=model, args=settings, train_dataset=train,
                      data_collator=lambda batch: collate(processor, batch))
    trainer.train()
    if args.full:
        model.save_pretrained("artifacts/adapter")
        processor.save_pretrained("artifacts/adapter")
    if test:
        model.gradient_checkpointing_disable()
        with model.disable_adapter():
            baseline = evaluate(model, processor, test)
        tuned = evaluate(model, processor, test)
        print(json.dumps({"base": baseline, "adapter": tuned}, indent=2))


if __name__ == "__main__":
    main()
