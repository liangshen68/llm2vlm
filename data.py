"""Dataset loader for LLaVA-Instruct-150K + OCR datasets with multi-crop support."""

import json
import os
import glob
from typing import Optional, List

import torch
from torch.utils.data import Dataset, ConcatDataset
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor

from model import select_best_grid, multi_crop_image


IMAGE_TOKEN = "<image>"
# Base tokens per tile from PseudoDeepStack (729 patches from SigLIP2 384/14)
TOKENS_PER_TILE = 729


# ---------------------------------------------------------------------------
# Conversation formatting (shared between dataset classes)
# ---------------------------------------------------------------------------

def format_conversation(
    conversations: list,
    tokenizer: AutoTokenizer,
    image_token_id: int,
    num_image_tokens: int,
    max_seq_length: int,
    start_id: int,
    end_id: int,
    return_id: int,
    message_id: int,
    channel_id: int,
):
    """Format multi-turn conversations using GPT-OSS chat template.

    Args:
        conversations: list of {from: "human"/"gpt", value: "..."}
        num_image_tokens: total image tokens to insert (tiles * 729)

    Returns:
        input_ids, labels, image_token_mask
    """
    all_input_ids = []
    all_labels = []

    # System message — masked from loss
    system_text = (
        "<|start|>system<|message|>You are a helpful vision-language assistant."
        "<|end|>"
    )
    system_ids = tokenizer.encode(system_text, add_special_tokens=False)
    all_input_ids.extend(system_ids)
    all_labels.extend([-100] * len(system_ids))

    for i, turn in enumerate(conversations):
        role = turn["from"]
        content = turn["value"]

        if role == "human":
            if IMAGE_TOKEN in content:
                parts = content.split(IMAGE_TOKEN)
                turn_text = "<|start|>user<|message|>"
                turn_ids = []
                prefix_ids = tokenizer.encode(turn_text, add_special_tokens=False)
                turn_ids.extend(prefix_ids)

                for pi, part in enumerate(parts):
                    if pi > 0:
                        # Insert all image tokens (multi-crop aware)
                        turn_ids.extend([image_token_id] * num_image_tokens)
                    part_text = part.strip()
                    if part_text:
                        part_ids = tokenizer.encode(part_text, add_special_tokens=False)
                        turn_ids.extend(part_ids)

                end_ids = tokenizer.encode("<|end|>", add_special_tokens=False)
                turn_ids.extend(end_ids)
            else:
                turn_text = f"<|start|>user<|message|>{content}<|end|>"
                turn_ids = tokenizer.encode(turn_text, add_special_tokens=False)

            all_input_ids.extend(turn_ids)
            all_labels.extend([-100] * len(turn_ids))

        elif role == "gpt":
            is_last = (i == len(conversations) - 1)
            end_token = "<|return|>" if is_last else "<|end|>"

            prefix_text = "<|start|>assistant<|channel|>final<|message|>"
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            response_text = content + end_token
            response_ids = tokenizer.encode(response_text, add_special_tokens=False)

            all_input_ids.extend(prefix_ids)
            all_labels.extend([-100] * len(prefix_ids))
            all_input_ids.extend(response_ids)
            all_labels.extend(response_ids)

    if len(all_input_ids) > max_seq_length:
        all_input_ids = all_input_ids[:max_seq_length]
        all_labels = all_labels[:max_seq_length]

    input_ids = torch.tensor(all_input_ids, dtype=torch.long)
    labels = torch.tensor(all_labels, dtype=torch.long)
    image_token_mask = (input_ids == image_token_id)

    return input_ids, labels, image_token_mask


# ---------------------------------------------------------------------------
# Image processing helpers
# ---------------------------------------------------------------------------

def process_image_multi_crop(image, image_processor, use_multi_crop, max_crop_tiles, tile_size):
    """Process an image into single or multi-tile pixel values.

    Returns:
        pixel_values: [T, 3, 384, 384] where T = num_tiles (1 for single, 1+grid for multi)
        num_tiles: int
    """
    if use_multi_crop:
        w, h = image.size
        grid = select_best_grid(w, h, max_tiles=max_crop_tiles, tile_size=tile_size)
        tiles = multi_crop_image(image, grid, tile_size=tile_size)
    else:
        tiles = [image]

    processed = []
    for tile in tiles:
        pv = image_processor(images=tile, return_tensors="pt")["pixel_values"][0]
        processed.append(pv)

    return torch.stack(processed), len(tiles)


# ---------------------------------------------------------------------------
# LLaVA-Instruct-150K dataset (file-based images)
# ---------------------------------------------------------------------------

class LLaVAInstructDataset(Dataset):
    """LLaVA-Instruct-150K dataset with GPT-OSS chat template formatting."""

    def __init__(
        self,
        dataset_path: str,
        coco_image_dir: str,
        tokenizer: AutoTokenizer,
        image_processor: AutoImageProcessor,
        max_seq_length: int = 4096,
        image_token_id: int = None,
        use_multi_crop: bool = True,
        max_crop_tiles: int = 6,
        tile_size: int = 384,
    ):
        self.coco_image_dir = coco_image_dir
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        self.image_token_id = image_token_id
        self.use_multi_crop = use_multi_crop
        self.max_crop_tiles = max_crop_tiles
        self.tile_size = tile_size

        json_path = self._find_json(dataset_path)
        with open(json_path) as f:
            self.data = json.load(f)

        self._init_special_tokens()
        print(f"Loaded {len(self.data)} samples from {json_path}")

    def _find_json(self, dataset_path: str) -> str:
        if os.path.isfile(dataset_path):
            return dataset_path
        pattern = os.path.join(dataset_path, "**", "llava_instruct_150k.json")
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
        flat = os.path.join(dataset_path, "llava_instruct_150k.json")
        if os.path.isfile(flat):
            return flat
        raise FileNotFoundError(f"Cannot find llava_instruct_150k.json in {dataset_path}")

    def _init_special_tokens(self):
        self.start_id = self.tokenizer.convert_tokens_to_ids("<|start|>")
        self.end_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        self.return_id = self.tokenizer.convert_tokens_to_ids("<|return|>")
        self.message_id = self.tokenizer.convert_tokens_to_ids("<|message|>")
        self.channel_id = self.tokenizer.convert_tokens_to_ids("<|channel|>")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # Load image
        image_file = sample["image"]
        image_path = os.path.join(self.coco_image_dir, f"COCO_train2014_{image_file}")
        if not os.path.exists(image_path):
            image_path = os.path.join(self.coco_image_dir, image_file)

        try:
            image = Image.open(image_path).convert("RGB")
        except (FileNotFoundError, OSError):
            image = Image.new("RGB", (384, 384), color=(128, 128, 128))

        # Process image (single or multi-crop)
        pixel_values, num_tiles = process_image_multi_crop(
            image, self.image_processor,
            self.use_multi_crop, self.max_crop_tiles, self.tile_size,
        )
        num_image_tokens = num_tiles * TOKENS_PER_TILE

        # Format conversation
        input_ids, labels, image_token_mask = format_conversation(
            conversations=sample["conversations"],
            tokenizer=self.tokenizer,
            image_token_id=self.image_token_id,
            num_image_tokens=num_image_tokens,
            max_seq_length=self.max_seq_length,
            start_id=self.start_id,
            end_id=self.end_id,
            return_id=self.return_id,
            message_id=self.message_id,
            channel_id=self.channel_id,
        )
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_token_mask": image_token_mask,
        }


# ---------------------------------------------------------------------------
# HuggingFace dataset wrapper (for OCR datasets with embedded images)
# ---------------------------------------------------------------------------

class HFDatasetWrapper(Dataset):
    """Wraps a HuggingFace dataset in LLaVA conversation format."""

    def __init__(
        self,
        hf_dataset_name: str,
        hf_config: str,
        tokenizer: AutoTokenizer,
        image_processor: AutoImageProcessor,
        max_seq_length: int = 4096,
        image_token_id: int = None,
        use_multi_crop: bool = True,
        max_crop_tiles: int = 6,
        tile_size: int = 384,
        split: str = "train",
        local_data_dir: str = None,
    ):
        from datasets import load_dataset

        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_seq_length = max_seq_length
        self.image_token_id = image_token_id
        self.use_multi_crop = use_multi_crop
        self.max_crop_tiles = max_crop_tiles
        self.tile_size = tile_size

        # Try local path first, fall back to HF Hub
        local_path = None
        if local_data_dir:
            candidate = os.path.join(local_data_dir, hf_config)
            if os.path.isdir(candidate):
                local_path = candidate

        if local_path:
            print(f"Loading local dataset {local_path} split={split}...")
            self.dataset = load_dataset("parquet", data_dir=local_path, split=split)
        else:
            print(f"Loading HF dataset {hf_dataset_name}/{hf_config} split={split}...")
            self.dataset = load_dataset(hf_dataset_name, hf_config, split=split)
        self._init_special_tokens()
        print(f"  Loaded {len(self.dataset)} samples")

    def _init_special_tokens(self):
        self.start_id = self.tokenizer.convert_tokens_to_ids("<|start|>")
        self.end_id = self.tokenizer.convert_tokens_to_ids("<|end|>")
        self.return_id = self.tokenizer.convert_tokens_to_ids("<|return|>")
        self.message_id = self.tokenizer.convert_tokens_to_ids("<|message|>")
        self.channel_id = self.tokenizer.convert_tokens_to_ids("<|channel|>")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]

        # Image is an embedded PIL Image from HF datasets
        image = sample["image"]
        if image is None:
            image = Image.new("RGB", (384, 384), color=(128, 128, 128))
        else:
            image = image.convert("RGB")

        # Process image
        pixel_values, num_tiles = process_image_multi_crop(
            image, self.image_processor,
            self.use_multi_crop, self.max_crop_tiles, self.tile_size,
        )
        num_image_tokens = num_tiles * TOKENS_PER_TILE

        # Ensure <image> tag exists in conversation (some OCR datasets omit it)
        conversations = list(sample["conversations"])
        has_image_tag = any(IMAGE_TOKEN in c["value"] for c in conversations)
        if not has_image_tag:
            for i, c in enumerate(conversations):
                if c["from"] == "human":
                    conversations[i] = {
                        "from": "human",
                        "value": IMAGE_TOKEN + "\n" + c["value"],
                    }
                    break

        # Format conversation
        input_ids, labels, image_token_mask = format_conversation(
            conversations=conversations,
            tokenizer=self.tokenizer,
            image_token_id=self.image_token_id,
            num_image_tokens=num_image_tokens,
            max_seq_length=self.max_seq_length,
            start_id=self.start_id,
            end_id=self.end_id,
            return_id=self.return_id,
            message_id=self.message_id,
            channel_id=self.channel_id,
        )
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "pixel_values": pixel_values,
            "image_token_mask": image_token_mask,
        }


# ---------------------------------------------------------------------------
# Mixed dataset + collate
# ---------------------------------------------------------------------------

def build_mixed_dataset(config, tokenizer, image_processor) -> Dataset:
    """Build a combined dataset from LLaVA-Instruct + OCR datasets."""
    datasets_list = []

    # Always include LLaVA-Instruct-150K
    llava_ds = LLaVAInstructDataset(
        dataset_path=config.dataset_path,
        coco_image_dir=config.coco_image_dir,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_seq_length=config.max_seq_length,
        image_token_id=config.image_token_id,
        use_multi_crop=config.use_multi_crop,
        max_crop_tiles=config.max_crop_tiles,
        tile_size=config.tile_size,
    )
    datasets_list.append(llava_ds)

    # Add OCR datasets
    if config.use_ocr_data:
        # Check for local data directory (look for datasets/lmms-lab/... next to dataset_path root)
        datasets_root = config.dataset_path
        # Walk up to find a "datasets" parent directory
        for _ in range(5):
            parent = os.path.dirname(datasets_root)
            if parent == datasets_root:
                break
            if os.path.basename(datasets_root).lower() == "datasets":
                break
            datasets_root = parent
        local_data_dir = os.path.join(datasets_root, "lmms-lab", "LLaVA-OneVision-Data")
        if not os.path.isdir(local_data_dir):
            local_data_dir = None

        for ocr_config in config.ocr_datasets:
            try:
                ocr_ds = HFDatasetWrapper(
                    hf_dataset_name="lmms-lab/LLaVA-OneVision-Data",
                    hf_config=ocr_config,
                    tokenizer=tokenizer,
                    image_processor=image_processor,
                    max_seq_length=config.max_seq_length,
                    image_token_id=config.image_token_id,
                    use_multi_crop=config.use_multi_crop,
                    max_crop_tiles=config.max_crop_tiles,
                    tile_size=config.tile_size,
                    local_data_dir=local_data_dir,
                )
                datasets_list.append(ocr_ds)
            except Exception as e:
                print(f"  Warning: Failed to load OCR dataset '{ocr_config}': {e}")

    if len(datasets_list) == 1:
        total = len(datasets_list[0])
        print(f"Using LLaVA-Instruct only: {total} samples")
        return datasets_list[0]

    combined = ConcatDataset(datasets_list)
    print(f"Combined dataset: {len(combined)} samples "
          f"({len(datasets_list)} sources)")
    return combined


def collate_fn(batch, pad_token_id: int = 0):
    """Collate function that pads sequences and pixel values to uniform size."""
    max_len = max(item["input_ids"].size(0) for item in batch)
    max_tiles = max(item["pixel_values"].size(0) for item in batch)

    input_ids_list = []
    labels_list = []
    attention_mask_list = []
    image_token_mask_list = []
    pixel_values_list = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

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

        # Pad pixel_values tiles to max_tiles
        pv = item["pixel_values"]  # [T, 3, 384, 384]
        num_tiles = pv.size(0)
        if num_tiles < max_tiles:
            pad_tiles = torch.zeros(
                max_tiles - num_tiles, *pv.shape[1:], dtype=pv.dtype
            )
            pv = torch.cat([pv, pad_tiles], dim=0)

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_mask_list.append(attention_mask)
        image_token_mask_list.append(image_token_mask)
        pixel_values_list.append(pv)

    return {
        "input_ids": torch.stack(input_ids_list),
        "labels": torch.stack(labels_list),
        "attention_mask": torch.stack(attention_mask_list),
        "pixel_values": torch.stack(pixel_values_list),  # [B, max_tiles, 3, 384, 384]
        "image_token_mask": torch.stack(image_token_mask_list),
    }
