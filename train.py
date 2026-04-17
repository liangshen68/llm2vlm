"""Training script for LLM2VLM finetuning with 1-8 GPU DDP support.

Single-GPU:   python train.py [args]
Multi-GPU:    torchrun --nproc_per_node=N train.py [args]
Convenience:  bash run/launch_train.sh [N] [args]
"""

import os
import time
import math

# Reduce HIP/CUDA memory fragmentation
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from functools import partial

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast

from config import VLMConfig, parse_args
from model import LLM2VLM
from data import build_mixed_dataset, collate_fn


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_distributed():
    """Initialize distributed training if launched via torchrun.

    Returns:
        (rank, local_rank, world_size) — (0, 0, 1) for single-GPU.
    """
    if "RANK" not in os.environ:
        return 0, 0, 1

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed():
    """Tear down process group if active."""
    if dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(config: VLMConfig):
    # -- Distributed setup --------------------------------------------------
    rank, local_rank, world_size = setup_distributed()
    is_main = (rank == 0)
    device = torch.device(f"cuda:{local_rank}")

    if is_main:
        print(f"Using {world_size} GPU(s)")
        print(f"Device: {device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(local_rank)}")
            mem_gb = torch.cuda.get_device_properties(local_rank).total_memory / (1024**3)
            print(f"GPU Memory: {mem_gb:.1f} GB")

    # -- Build model --------------------------------------------------------
    if is_main:
        print("\n=== Loading model ===")

    model = LLM2VLM(config, device=device)
    model.vision_extractor.to(device)
    model.projector.to(device)

    # Wrap with DDP for multi-GPU
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if world_size > 1 else model

    # -- Build dataset ------------------------------------------------------
    if is_main:
        print("\n=== Loading dataset ===")

    dataset = build_mixed_dataset(config, raw_model.tokenizer, raw_model.image_processor)

    # Distributed sampler splits data across ranks
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True,
        )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=partial(collate_fn, pad_token_id=raw_model.tokenizer.pad_token_id),
        drop_last=True,
    )

    # -- Gradient accumulation adjustment -----------------------------------
    # Scale down grad accum to maintain the same effective batch size.
    # effective_batch = batch_size * world_size * grad_accum
    grad_accum = max(1, config.gradient_accumulation_steps // world_size)

    # -- Optimizer ----------------------------------------------------------
    projector_params = list(raw_model.projector.parameters())
    lora_params = [p for n, p in raw_model.llm.named_parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": projector_params, "lr": config.learning_rate},
            {"params": lora_params, "lr": config.lora_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    # -- LR scheduler -------------------------------------------------------
    num_training_steps = len(dataloader) // grad_accum * config.num_epochs
    num_warmup_steps = int(num_training_steps * config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)

    effective_batch = config.batch_size * world_size * grad_accum
    if is_main:
        print(f"\n=== Training config ===")
        print(f"  GPUs: {world_size}")
        print(f"  Dataset size: {len(dataset)}")
        print(f"  Per-GPU batch size: {config.batch_size}")
        print(f"  Gradient accumulation: {grad_accum}")
        print(f"  Effective batch size: {effective_batch}")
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
        print(f"  Gradient checkpointing: {config.gradient_checkpointing}")

    # -- Output dirs --------------------------------------------------------
    if is_main:
        os.makedirs(config.output_dir, exist_ok=True)
        os.makedirs(config.checkpoint_dir, exist_ok=True)

    # -- Training loop ------------------------------------------------------
    global_step = 0
    running_loss = 0.0
    raw_model.projector.train()
    raw_model.llm.train()

    if is_main:
        print("\n=== Starting training ===")
    start_time = time.time()

    for epoch in range(config.num_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)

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
                loss = outputs["loss"] / grad_accum

            # Backward
            loss.backward()
            running_loss += loss.item()

            # Optimizer step at accumulation boundary
            if (step + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    list(projector_params) + list(lora_params),
                    config.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # Logging (rank 0 only)
                if is_main and global_step % config.logging_steps == 0:
                    avg_loss = running_loss / config.logging_steps
                    elapsed = time.time() - start_time
                    samples_per_sec = (
                        global_step
                        * config.batch_size
                        * world_size
                        * grad_accum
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

                # Checkpoint (rank 0 saves, all ranks barrier)
                if global_step % config.save_steps == 0:
                    if is_main:
                        ckpt_dir = os.path.join(
                            config.checkpoint_dir, f"checkpoint-{global_step}"
                        )
                        raw_model.save_trainable(ckpt_dir)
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
                    if world_size > 1:
                        dist.barrier()

    # -- Save final model ---------------------------------------------------
    total_time = time.time() - start_time
    if is_main:
        print(f"\n=== Training complete ===")
        print(f"  Total time: {total_time:.0f}s ({total_time/3600:.1f}h)")
        print(f"  Final step: {global_step}")

        final_dir = os.path.join(config.output_dir, "final_model")
        raw_model.save_trainable(final_dir)
        print(f"  Final model saved to {final_dir}")

    cleanup_distributed()


if __name__ == "__main__":
    config = parse_args()
    train(config)
