"""Dataset loader for LLaVA-Instruct-150K with GPT-OSS chat template."""

import json
import os
import glob
from typing import Optional

import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor


IMAGE_TOKEN = "<image>"
# Number of visual tokens from PseudoDeepStack (729 patches from SigLIP2 384/14)
NUM_IMAGE_TOKENS = 729


class LLaVAInstructDataset(Dataset):
    """LLaVA-Instruct-150K dataset with GPT-OSS chat template formatting."""

    def __init__(
        self,
        dataset_path: str,
        coco_image_dir: str,
        tokenizer: AutoTokenizer,
        image_processor: AutoImageProcessor,
        max_seq_length: int = 2048,
        image_token_id: int = None,
    ):
        self.coco_image_dir = coco_image_dir
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        self.image_token_id = image_token_id

        # Find the JSON file
        json_path = self._find_json(dataset_path)
        with open(json_path) as f:
            self.data = json.load(f)

        # Pre-compute special token IDs
        self.start_id = tokenizer.convert_tokens_to_ids("<|start|>")
        self.end_id = tokenizer.convert_tokens_to_ids("<|end|>")
        self.return_id = tokenizer.convert_tokens_to_ids("<|return|>")
        self.message_id = tokenizer.convert_tokens_to_ids("<|message|>")
        self.channel_id = tokenizer.convert_tokens_to_ids("<|channel|>")

        print(f"Loaded {len(self.data)} samples from {json_path}")

    def _find_json(self, dataset_path: str) -> str:
        """Find the llava_instruct_150k.json file."""
        # Direct path
        if os.path.isfile(dataset_path):
            return dataset_path
        # In snapshots (huggingface cache format)
        pattern = os.path.join(dataset_path, "**", "llava_instruct_150k.json")
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
        # Flat directory
        flat = os.path.join(dataset_path, "llava_instruct_150k.json")
        if os.path.isfile(flat):
            return flat
        raise FileNotFoundError(f"Cannot find llava_instruct_150k.json in {dataset_path}")

    def __len__(self):
        return len(self.data)

    def _format_conversation(self, conversations: list) -> tuple:
        """Format multi-turn conversations using GPT-OSS chat template.

        Returns:
            input_ids: full token sequence
            labels: tokens with prompt/image positions masked to -100
            image_token_mask: boolean mask where image tokens are
        """
        # Build the text with image token placeholders expanded
        # We'll manually construct the chat format to control label masking

        all_input_ids = []
        all_labels = []

        # System message — masked from loss
        system_text = (
            "<|start|>system<|message|>You are a helpful vision-language assistant."
            "<|end|>"
        )
        system_ids = self.tokenizer.encode(system_text, add_special_tokens=False)
        all_input_ids.extend(system_ids)
        all_labels.extend([-100] * len(system_ids))

        for i, turn in enumerate(conversations):
            role = turn["from"]
            content = turn["value"]

            if role == "human":
                # Check if content has <image> placeholder
                if IMAGE_TOKEN in content:
                    # Split around <image> and insert image token IDs
                    parts = content.split(IMAGE_TOKEN)
                    turn_text = f"<|start|>user<|message|>"

                    turn_ids = []
                    prefix_ids = self.tokenizer.encode(turn_text, add_special_tokens=False)
                    turn_ids.extend(prefix_ids)

                    for pi, part in enumerate(parts):
                        if pi > 0:
                            # Insert image token placeholders
                            turn_ids.extend([self.image_token_id] * NUM_IMAGE_TOKENS)
                        part_text = part.strip()
                        if part_text:
                            part_ids = self.tokenizer.encode(part_text, add_special_tokens=False)
                            turn_ids.extend(part_ids)

                    end_ids = self.tokenizer.encode("<|end|>", add_special_tokens=False)
                    turn_ids.extend(end_ids)
                else:
                    turn_text = f"<|start|>user<|message|>{content}<|end|>"
                    turn_ids = self.tokenizer.encode(turn_text, add_special_tokens=False)

                all_input_ids.extend(turn_ids)
                all_labels.extend([-100] * len(turn_ids))  # mask user turns

            elif role == "gpt":
                # Determine if this is the last assistant turn
                is_last = (i == len(conversations) - 1)
                end_token = "<|return|>" if is_last else "<|end|>"

                # Prefix (masked) and response (not masked)
                prefix_text = "<|start|>assistant<|channel|>final<|message|>"
                prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)

                response_text = content + end_token
                response_ids = self.tokenizer.encode(response_text, add_special_tokens=False)

                all_input_ids.extend(prefix_ids)
                all_labels.extend([-100] * len(prefix_ids))  # mask prefix

                all_input_ids.extend(response_ids)
                all_labels.extend(response_ids)  # train on response

        # Truncate to max_seq_length
        if len(all_input_ids) > self.max_seq_length:
            all_input_ids = all_input_ids[: self.max_seq_length]
            all_labels = all_labels[: self.max_seq_length]

        input_ids = torch.tensor(all_input_ids, dtype=torch.long)
        labels = torch.tensor(all_labels, dtype=torch.long)
        image_token_mask = (input_ids == self.image_token_id)

        return input_ids, labels, image_token_mask

    def __getitem__(self, idx):
        sample = self.data[idx]

        # Load and process image
        image_file = sample["image"]
        # COCO images: COCO_train2014_000000XXXXXX.jpg format
        image_path = os.path.join(self.coco_image_dir, f"COCO_train2014_{image_file}")
        if not os.path.exists(image_path):
            # Try without prefix
            image_path = os.path.join(self.coco_image_dir, image_file)

        try:
            image = Image.open(image_path).convert("RGB")
        except (FileNotFoundError, OSError):
            # Fallback: create a blank image if file missing
            image = Image.new("RGB", (384, 384), color=(128, 128, 128))

        pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"][0]

        # Format conversation
        input_ids, labels, image_token_mask = self._format_conversation(sample["conversations"])

        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_token_mask": image_token_mask,
        }


def collate_fn(batch, pad_token_id: int = 0):
    """Collate function that pads sequences to the same length."""
    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids_list = []
    labels_list = []
    attention_mask_list = []
    image_token_mask_list = []
    pixel_values_list = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        # Pad on the right
        input_ids = torch.cat([
            item["input_ids"],
            torch.full((pad_len,), pad_token_id, dtype=torch.long),
        ])
        labels = torch.cat([
            item["labels"],
            torch.full((pad_len,), -100, dtype=torch.long),
        ])
        attention_mask = torch.cat([
            item["attention_mask"],
            torch.zeros(pad_len, dtype=torch.long),
        ])
        image_token_mask = torch.cat([
            item["image_token_mask"],
            torch.zeros(pad_len, dtype=torch.bool),
        ])

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_mask_list.append(attention_mask)
        image_token_mask_list.append(image_token_mask)
        pixel_values_list.append(item["pixel_values"])

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attention_mask_list),
        "pixel_values": torch.stack(pixel_values_list),
        "image_token_mask": torch.stack(image_token_mask_list),
    }
