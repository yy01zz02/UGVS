import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import Trainer
from transformers import TrainingArguments
from transformers import AutoProcessor
from ugvs.interface.cropping import crop_image
from ugvs.interface.grounding import rescale_grounding_coordinates
from ugvs.data.labeling_prompt import validate_trace
from ugvs.vlm.image_budget import fit_image_to_token_budget
from ugvs.vlm.image_budget import resolve_patch_factor
from ugvs.vlm.prompting import interleave_crop_placeholders


class GroundingDataset(Dataset):

    def __init__(self, traces, processor, data_root, max_length=4096,
                 max_image_tokens=1024):
        self._traces = traces
        self._processor = processor
        self._data_root = os.path.abspath(data_root)
        self._max_length = max_length
        self._max_image_tokens = max_image_tokens
        self._image_patch_factor = resolve_patch_factor(processor)
        self._visual_token_ids = {
            processor.tokenizer.convert_tokens_to_ids(token)
            for token in [
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ]
        }
        self._visual_token_ids.discard(None)

    def __len__(self):
        return len(self._traces)

    def __getitem__(self, idx):
        item = self._traces[idx]
        trace_text = item.get("training_text") or item.get("trace")
        if not trace_text:
            raise ValueError(f"Trace {idx} has no training_text or trace field")

        question = item.get("question") or self._extract_question(trace_text)
        assistant_text = self._strip_question(trace_text)
        source_image, crop_images = self._load_images(item)
        model_image = fit_image_to_token_budget(
            source_image, self._max_image_tokens, self._image_patch_factor
        )
        regions = item.get("region_sequence") or item.get("steps") or []
        expected_boxes = [region["bbox"] for region in regions]
        validation_text = trace_text
        if not trace_text.lstrip().lower().startswith("question:"):
            validation_text = f"Question: {question}\n{trace_text}"
        is_valid, validation_message = validate_trace(
            validation_text,
            expected_boxes,
            image_width=source_image.size[0],
            image_height=source_image.size[1],
            coordinate_type="absolute",
        )
        if not is_valid:
            raise ValueError(f"Invalid trace {idx}: {validation_message}")
        if model_image.size != source_image.size:
            assistant_text = rescale_grounding_coordinates(
                assistant_text,
                model_image.size[0] / source_image.size[0],
                model_image.size[1] / source_image.size[1],
                width=model_image.size[0],
                height=model_image.size[1],
            )
        assistant_text = interleave_crop_placeholders(
            assistant_text, len(crop_images)
        )

        user_message = {
            "role": "user",
            "content": [
                {"type": "image", "image": model_image},
                {"type": "text", "text": question},
            ],
        }
        prompt_messages = [user_message]
        full_messages = [
            user_message,
            {"role": "assistant", "content": assistant_text},
        ]
        prompt_text = self._processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        full_text = self._processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )

        images = [model_image] + crop_images
        encodings = self._processor(
            text=[full_text],
            images=images,
            truncation=False,
            max_length=self._max_length,
            padding="max_length",
            return_tensors="pt",
        )
        sequence_length = encodings["input_ids"].shape[1]
        if sequence_length > self._max_length:
            raise ValueError(
                f"Trace {idx} has {sequence_length} tokens, exceeding max_length={self._max_length}"
            )
        prompt_encodings = self._processor(
            text=[prompt_text],
            images=[model_image],
            truncation=False,
            max_length=self._max_length,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].squeeze(0)
        attention_mask = encodings["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        prompt_ids = prompt_encodings["input_ids"].squeeze(0)
        prompt_length = prompt_ids.shape[0]
        if prompt_length > labels.shape[0] or not torch.equal(
            input_ids[:prompt_length], prompt_ids
        ):
            raise ValueError(f"Trace {idx} has an inconsistent prompt prefix")
        labels[:prompt_length] = -100
        labels[attention_mask == 0] = -100
        for token_id in self._visual_token_ids:
            labels[input_ids == token_id] = -100
        if not torch.any(labels != -100):
            raise ValueError(f"Trace {idx} has no assistant tokens for SFT")

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        for key, value in encodings.items():
            if key not in result:
                result[key] = value
        return result

    @staticmethod
    def _extract_question(trace_text):
        first_line = trace_text.splitlines()[0] if trace_text else ""
        if first_line.lower().startswith("question:"):
            return first_line.split(":", 1)[1].strip()
        raise ValueError("Trace has no explicit question field")

    @staticmethod
    def _strip_question(trace_text):
        lines = trace_text.splitlines()
        if lines and lines[0].lower().startswith("question:"):
            lines = lines[1:]
        return "\n".join(lines).strip()

    def _resolve_path(self, path):
        if not path:
            return None
        if os.path.isabs(path):
            return path
        return os.path.join(self._data_root, path)

    @staticmethod
    def _open_rgb(path):
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    def _load_images(self, item):
        source = item.get("source", {})
        image_path = (
            source.get("image_path")
            or item.get("image_path")
            or item.get("image")
        )
        resolved_image_path = self._resolve_path(image_path)
        if not resolved_image_path or not os.path.exists(resolved_image_path):
            raise FileNotFoundError(f"Source image not found: {image_path}")
        source_image = self._open_rgb(resolved_image_path)

        regions = item.get("region_sequence") or item.get("steps") or []
        crop_images = []
        for region in regions:
            box = region.get("bbox")
            if not box or len(box) != 4:
                raise ValueError("Each grounding step needs an absolute-pixel bbox")
            crop_images.append(crop_image(source_image, box))
        return source_image, crop_images


class DataCollatorForSFT:

    def __call__(self, batch):
        collated = {}
        keys = set().union(*(item.keys() for item in batch))
        for key in keys:
            values = [item[key] for item in batch if key in item]
            if len(values) != len(batch):
                raise ValueError(f"Inconsistent processor field in batch: {key}")
            if key in {"input_ids", "attention_mask", "labels"}:
                collated[key] = torch.stack(values)
            elif torch.is_tensor(values[0]):
                collated[key] = torch.cat(values, dim=0)
            else:
                collated[key] = values
        return collated


def load_jsonl(path, max_instances=None):
    if max_instances is not None and max_instances <= 0:
        raise ValueError("max_instances must be positive")
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}") from exc
            if max_instances is not None and len(records) >= max_instances:
                break
    if not records:
        raise ValueError(f"No training records found in {path}")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_image_tokens", type=int, default=1024)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--deepspeed", type=str, default=None)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    all_traces = load_jsonl(args.data_path, args.max_instances)
    data_root = args.data_root or os.path.dirname(os.path.dirname(args.data_path))

    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    grounding_tokens = ["<grounding>", "</grounding>"]
    num_added = processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": grounding_tokens},
        replace_additional_special_tokens=False,
    )
    if num_added:
        model.resize_token_embeddings(len(processor.tokenizer))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    dataset = GroundingDataset(
        all_traces,
        processor,
        data_root=data_root,
        max_length=args.max_length,
        max_image_tokens=args.max_image_tokens,
    )
    data_collator = DataCollatorForSFT()

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        bf16=True,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
        deepspeed=args.deepspeed,
        dataloader_num_workers=args.dataloader_num_workers,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
