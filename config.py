"""Configuration and optimal auto-tuning for LLM2VLM finetuning."""

import argparse
import math
import os
from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class VLMConfig:
    # Model paths
    vision_model: str = "./models/google/siglip2-so400m-patch14-384"
    llm_model: str = "./models/openai/gpt-oss-20b"
    dataset_path: str = "./datasets/liuhaotian/LLaVA-Instruct-150K"
    coco_image_dir: str = "./datasets/coco2014/train2014"
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"

    # Vision encoder
    vision_hidden_size: int = 1152
    vision_num_layers: int = 27
    num_image_tokens: int = 729  # (384/14)^2
    pseudo_deep_stack_layers: tuple = (8, 17, 26)  # 0-indexed

    # Projector
    projector_input_dim: int = 3456  # 3 * 1152
    projector_hidden_dim: int = 3456
    projector_output_dim: int = 2880  # GPT-OSS hidden_size

    # LLM
    llm_hidden_size: int = 2880
    llm_num_layers: int = 24

    # LoRA
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: list = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    use_qlora: bool = False

    # Multi-crop vision
    use_multi_crop: bool = True
    max_crop_tiles: int = 4  # max grid tiles (excluding overview); 4+1=5 tiles, 3645 tokens
    tile_size: int = 384

    # OCR datasets (from lmms-lab/LLaVA-OneVision-Data)
    use_ocr_data: bool = True
    ocr_datasets: list = field(default_factory=lambda: [
        "textocr(gpt4v)",
        "llavar_gpt4_20k",
        "st_vqa(cauldron,llava_format)",
        "textcaps",
        "chartqa(cauldron,llava_format)",
        "infographic_vqa_llava_format",
        "sroie",
    ])

    # Training
    num_epochs: int = 1
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4  # projector LR
    lora_learning_rate: float = 2e-5  # LoRA LR
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    max_seq_length: int = 4096
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Checkpointing
    save_steps: int = 500
    logging_steps: int = 10

    # Unsloth
    use_unsloth: bool = False

    # Optimal auto-tuning
    optimal: bool = False

    # Special tokens
    image_token: str = "<image>"
    image_token_id: Optional[int] = None  # set during tokenizer init


class OptimalConfigurator:
    """Auto-tune training hyperparameters based on hardware."""

    def __init__(self, config: VLMConfig, device_id: int = 0):
        self.config = config
        self.device_id = device_id

    def probe_gpu_memory(self) -> float:
        """Return available GPU memory in GB."""
        if not torch.cuda.is_available():
            return 0.0
        props = torch.cuda.get_device_properties(self.device_id)
        return props.total_memory / (1024 ** 3)

    def estimate_model_memory_gb(self) -> float:
        """Estimate total static model memory footprint in GB."""
        # SigLIP2-SO400M: ~1.6GB in fp32, ~0.8GB in bf16
        vision_mem = 0.8
        # GPT-OSS-20B: ~42GB in bf16 (dequantized from MXFP4)
        llm_mem = 42.0
        # LoRA params: relatively small
        # r=64, 4 targets per layer, 24 layers
        # Each target: 2880*64*2 * 2 bytes (bf16) = ~720KB
        lora_mem = 24 * 4 * 2880 * self.config.lora_r * 2 * 2 / (1024 ** 3)
        # Projector: ~80MB
        projector_mem = 0.08
        return vision_mem + llm_mem + lora_mem + projector_mem

    def estimate_per_sample_activation_gb(self) -> float:
        """Estimate activation memory per sample in GB.

        With gradient checkpointing enabled (default), only ~sqrt(layers)
        checkpoints are stored instead of all layer activations.
        """
        hidden = self.config.llm_hidden_size
        expert_hidden = hidden * 2  # typical MoE expert expansion
        num_active = 4  # top-4 routing
        layers = self.config.llm_num_layers
        bytes_per_elem = 2  # bf16

        activation_bytes = (
            hidden * self.config.max_seq_length * layers * bytes_per_elem * 4  # attention
            + expert_hidden * self.config.max_seq_length * num_active * layers * bytes_per_elem * 2  # MLP
        )

        if self.config.gradient_checkpointing:
            # Gradient checkpointing stores only checkpoint boundaries (~sqrt(layers))
            # plus recomputes during backward — roughly 3-5x memory reduction
            activation_bytes //= 4

        return activation_bytes / (1024 ** 3)

    def configure(self) -> VLMConfig:
        """Auto-tune config based on hardware."""
        gpu_mem = self.probe_gpu_memory()
        if gpu_mem == 0:
            print("[Optimal] No GPU detected, using defaults")
            return self.config

        model_mem = self.estimate_model_memory_gb()
        per_sample_mem = self.estimate_per_sample_activation_gb()
        available = gpu_mem - model_mem - 2.0  # 2GB headroom

        print(f"[Optimal] GPU memory: {gpu_mem:.1f} GB")
        print(f"[Optimal] Estimated model memory: {model_mem:.1f} GB")
        print(f"[Optimal] Available for activations: {available:.1f} GB")
        print(f"[Optimal] Est. per-sample activation: {per_sample_mem:.3f} GB")

        # Batch size
        if available > 0 and per_sample_mem > 0:
            max_batch = int(available / per_sample_mem)
            max_batch = max(1, min(max_batch, 32))  # cap at 32
            self.config.batch_size = max_batch
        else:
            self.config.batch_size = 1

        # Gradient accumulation to reach effective batch ~32
        target_effective = 32
        self.config.gradient_accumulation_steps = max(
            1, target_effective // self.config.batch_size
        )

        # LoRA config based on memory
        if available < 80:
            self.config.lora_r = 64
            self.config.lora_alpha = 128
        else:
            self.config.lora_r = 128
            self.config.lora_alpha = 256

        # Learning rates — cosine schedule configured in train.py
        self.config.learning_rate = 2e-4
        self.config.lora_learning_rate = 2e-5

        print(f"[Optimal] batch_size={self.config.batch_size}")
        print(f"[Optimal] gradient_accumulation_steps={self.config.gradient_accumulation_steps}")
        print(f"[Optimal] lora_r={self.config.lora_r}, lora_alpha={self.config.lora_alpha}")
        print(f"[Optimal] use_qlora={self.config.use_qlora}")

        return self.config


def parse_args() -> VLMConfig:
    """Parse CLI arguments into VLMConfig."""
    parser = argparse.ArgumentParser(description="LLM2VLM: Optimal VLM Finetuning")

    # Paths
    parser.add_argument("--vision_model", type=str, default=VLMConfig.vision_model)
    parser.add_argument("--llm_model", type=str, default=VLMConfig.llm_model)
    parser.add_argument("--dataset_path", type=str, default=VLMConfig.dataset_path)
    parser.add_argument("--coco_image_dir", type=str, default=VLMConfig.coco_image_dir)
    parser.add_argument("--output_dir", type=str, default=VLMConfig.output_dir)
    parser.add_argument("--checkpoint_dir", type=str, default=VLMConfig.checkpoint_dir)

    # LoRA
    parser.add_argument("--lora_r", type=int, default=VLMConfig.lora_r)
    parser.add_argument("--lora_alpha", type=int, default=VLMConfig.lora_alpha)
    parser.add_argument("--lora_dropout", type=float, default=VLMConfig.lora_dropout)
    parser.add_argument("--use_qlora", action="store_true")

    # Training
    parser.add_argument("--num_epochs", type=int, default=VLMConfig.num_epochs)
    parser.add_argument("--batch_size", type=int, default=VLMConfig.batch_size)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=VLMConfig.gradient_accumulation_steps)
    parser.add_argument("--learning_rate", type=float, default=VLMConfig.learning_rate)
    parser.add_argument("--lora_learning_rate", type=float, default=VLMConfig.lora_learning_rate)
    parser.add_argument("--max_seq_length", type=int, default=VLMConfig.max_seq_length)
    parser.add_argument("--save_steps", type=int, default=VLMConfig.save_steps)
    parser.add_argument("--logging_steps", type=int, default=VLMConfig.logging_steps)

    # Multi-crop / OCR
    parser.add_argument("--use_multi_crop", action="store_true", default=True)
    parser.add_argument("--no_multi_crop", dest="use_multi_crop", action="store_false")
    parser.add_argument("--max_crop_tiles", type=int, default=VLMConfig.max_crop_tiles)
    parser.add_argument("--use_ocr_data", action="store_true", default=True)
    parser.add_argument("--no_ocr_data", dest="use_ocr_data", action="store_false")

    # Features
    parser.add_argument("--use_unsloth", action="store_true")
    parser.add_argument("--optimal", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--no_gradient_checkpointing", dest="gradient_checkpointing", action="store_false")

    # Inference / export
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--model_dir", type=str, default=None)

    args = parser.parse_args()

    config = VLMConfig()
    for key, value in vars(args).items():
        if hasattr(config, key):
            setattr(config, key, value)

    if config.optimal:
        device_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        # When CUDA_VISIBLE_DEVICES is set, PyTorch sees device 0
        configurator = OptimalConfigurator(config, device_id=0)
        config = configurator.configure()

    return config
