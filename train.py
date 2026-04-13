"""Training script for LLM2VLM finetuning on single GPU."""

import os
import sys
import time
import json
import math
from functools import partial

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from config import VLMConfig, parse_args
from model import LLM2VLM
from data import LLaVAInstructDataset, collate_fn


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Cosine LR scheduler with linear warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(config: VLMConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Memory: {mem_gb:.1f} GB")

    # Build model
    print("\n=== Loading model ===")
    model = LLM2VLM(config)

    # Move trainable components to device (LLM already on device via device_map)
    model.vision_extractor.to(device)
    model.projector.to(device)

    # Build dataset
    print("\n=== Loading dataset ===")
    dataset = LLaVAInstructDataset(
        dataset_path=config.dataset_path,
        coco_image_dir=config.coco_image_dir,
        tokenizer=model.tokenizer,
        image_processor=model.image_processor,
        max_seq_length=config.max_seq_length,
        image_token_id=config.image_token_id,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=partial(collate_fn, pad_token_id=model.tokenizer.pad_token_id),
        drop_last=True,
    )

    # Setup optimizer with separate param groups
    projector_params = list(model.projector.parameters())
    lora_params = [p for n, p in model.llm.named_parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": projector_params, "lr": config.learning_rate},
            {"params": lora_params, "lr": config.lora_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    # LR scheduler
    num_training_steps = (
        len(dataloader) // config.gradient_accumulation_steps * config.num_epochs
    )
    num_warmup_steps = int(num_training_steps * config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)

    print(f"\n=== Training config ===")
    print(f"  Dataset size: {len(dataset)}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")
    print(f"  Effective batch size: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Total steps: {num_training_steps}")
    print(f"  Warmup steps: {num_warmup_steps}")
    print(f"  Projector LR: {config.learning_rate}")
    print(f"  LoRA LR: {config.lora_learning_rate}")
    print(f"  LoRA r={config.lora_r}, alpha={config.lora_alpha}")
    print(f"  Use QLoRA: {config.use_qlora}")
    print(f"  Use Unsloth: {config.use_unsloth}")
    print(f"  Max seq length: {config.max_seq_length}")
    print(f"  BF16: {config.bf16}")

    # Create output dirs
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Training loop
    global_step = 0
    running_loss = 0.0
    model.projector.train()
    model.llm.train()

    print("\n=== Starting training ===")
    start_time = time.time()

    for epoch in range(config.num_epochs):
        for step, batch in enumerate(dataloader):
            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            image_token_mask = batch["image_token_mask"].to(device)

            # Forward pass with bf16 autocast
            with autocast("cuda", dtype=torch.bfloat16, enabled=config.bf16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    labels=labels,
                    image_token_mask=image_token_mask,
                )
                loss = outputs["loss"] / config.gradient_accumulation_steps

            # Backward
            loss.backward()
            running_loss += loss.item()

            # Optimizer step at accumulation boundary
            if (step + 1) % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(projector_params) + list(lora_params),
                    config.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Logging
                if global_step % config.logging_steps == 0:
                    avg_loss = running_loss / config.logging_steps
                    elapsed = time.time() - start_time
                    samples_per_sec = (
                        global_step
                        * config.batch_size
                        * config.gradient_accumulation_steps
                        / elapsed
                    )
                    lr_proj = scheduler.get_last_lr()[0]
                    lr_lora = scheduler.get_last_lr()[1] if len(scheduler.get_last_lr()) > 1 else lr_proj
                    print(
                        f"  Step {global_step}/{num_training_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR(proj): {lr_proj:.2e} | "
                        f"LR(lora): {lr_lora:.2e} | "
                        f"Samples/s: {samples_per_sec:.1f} | "
                        f"Elapsed: {elapsed:.0f}s"
                    )
                    running_loss = 0.0

                # Checkpoint
                if global_step % config.save_steps == 0:
                    ckpt_dir = os.path.join(
                        config.checkpoint_dir, f"checkpoint-{global_step}"
                    )
                    model.save_trainable(ckpt_dir)
                    # Save optimizer state
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "global_step": global_step,
                            "epoch": epoch,
                        },
                        os.path.join(ckpt_dir, "training_state.pt"),
                    )
                    print(f"  Checkpoint saved at step {global_step}")

    # Save final model
    total_time = time.time() - start_time
    print(f"\n=== Training complete ===")
    print(f"  Total time: {total_time:.0f}s ({total_time/3600:.1f}h)")
    print(f"  Final step: {global_step}")

    final_dir = os.path.join(config.output_dir, "final_model")
    model.save_trainable(final_dir)
    print(f"  Final model saved to {final_dir}")


if __name__ == "__main__":
    config = parse_args()
    train(config)
