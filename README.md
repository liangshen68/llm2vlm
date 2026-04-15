# LLM2VLM: Finetuning LLMs into Vision-Language Models

A complete system for turning a large language model into a vision-language model (VLM) by adding a frozen vision encoder, a trainable MLP projector, and LoRA adapters. Built and tested on AMD MI308X GPUs with ROCm.

The default configuration finetunes **GPT-OSS-20B** (a 20B-parameter Mixture-of-Experts LLM) with **SigLIP2-SO400M** as the vision encoder, trained on **LLaVA-Instruct-150K**. The system includes MXFP4-to-bf16 manual dequantization to work around ROCm incompatibility with MXFP4 quantized weights (native MXFP4 Triton kernels lack autograd backward support required for training).

## Architecture

```
Image (384x384)
  -> SigLIP2-SO400M (frozen, 27 layers, hidden=1152)
  -> PseudoDeepStack: extract layers {8, 17, 26}, concat -> [B, 729, 3456]
  -> MLP Projector: Linear(3456,3456) -> GELU -> Linear(3456,2880), trainable
  -> GPT-OSS-20B (frozen MoE: 24 layers, hidden=2880, 32 experts top-4, LoRA on q/k/v/o_proj)
  -> Text output
```

- **729 image tokens** (27x27 patches from 384/14) replace `<image>` placeholder token embeddings with projected vision features
- **LoRA** applied to attention projections with separate learning rates (2e-5 for LoRA vs 2e-4 for projector)
- **MXFP4 dequantization** handles GPT-OSS-20B's Microscaling FP4 quantized expert weights, which require bf16 dequantization for training (native MXFP4 Triton kernels lack autograd backward support)

## Files

| File | Purpose |
|------|---------|
| `config.py` | Configuration dataclass + OptimalConfigurator for auto-tuning batch size, LoRA rank, and gradient accumulation based on GPU memory |
| `model.py` | Core VLM architecture: MXFP4 dequantization, PseudoDeepStack feature extraction, MLP projector, LLM2VLM model class with dual stop token generation |
| `data.py` | LLaVA-Instruct-150K dataset loader with chat template formatting, label masking, and image token expansion |
| `train.py` | Training loop with separate optimizer param groups, cosine schedule with warmup, gradient accumulation, bf16 autocast |
| `inference.py` | Inference from a saved training checkpoint |
| `export.py` | Export merged model to HuggingFace-ready format (sharded safetensors + custom modeling code for `trust_remote_code`) |
| `test.py` | Test inference from exported HF-ready model, supports single and batch testing |

## Requirements

### Hardware

- AMD Instinct MI308X GPU (192 GB HBM3) or equivalent with ROCm support
- Tested on single GPU; multi-GPU not yet implemented

### Software

| Package | Version |
|---------|---------|
| ROCm | 7.1+ |
| PyTorch | 2.10+ (ROCm build) |
| Transformers | 5.2+ |
| PEFT | 0.18+ |
| bitsandbytes | 0.49+ |
| accelerate | 1.13+ |
| unsloth | 2026.2+ (optional) |
| safetensors | latest |
| Pillow | latest |

```bash
pip install torch transformers peft bitsandbytes accelerate safetensors pillow
```

### Models (from HuggingFace)

By default, the following model files are expected in the `models/` directory:

| Path | HuggingFace Source |
|------|--------------------|
| `models/google/siglip2-so400m-patch14-384` | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) |
| `models/openai/gpt-oss-20b` | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) |

Download them with the HuggingFace CLI:

```bash
mkdir -p models/google models/openai
huggingface-cli download google/siglip2-so400m-patch14-384 --local-dir models/google/siglip2-so400m-patch14-384
huggingface-cli download openai/gpt-oss-20b --local-dir models/openai/gpt-oss-20b
```

### Datasets (from HuggingFace)

By default, the following datasets are expected in the `datasets/` directory:

| Path | HuggingFace Source | Description |
|------|--------------------|-------------|
| `datasets/coco2014/train2014/` | [COCO 2014 Train Images](https://huggingface.co/datasets/mscoco) | Training images (~83K JPEG files) |
| `datasets/liuhaotian/LLaVA-Instruct-150K/` | [liuhaotian/LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) | 150K instruction-following conversations referencing COCO images |

```bash
mkdir -p datasets
huggingface-cli download liuhaotian/LLaVA-Instruct-150K --local-dir datasets/liuhaotian/LLaVA-Instruct-150K
# For COCO 2014, download and extract train2014.zip into datasets/coco2014/
```

Model and dataset paths can be overridden in `config.py`.

## Usage

### Training

```bash
# Full training (single GPU)
CUDA_VISIBLE_DEVICES=0 python train.py

# Training with auto-tuned hyperparameters
CUDA_VISIBLE_DEVICES=0 python train.py --optimal

# Training with QLoRA (lower memory)
CUDA_VISIBLE_DEVICES=0 python train.py --use_qlora

# Training with Unsloth backend (optional)
CUDA_VISIBLE_DEVICES=0 python train.py --use_unsloth
```

### Inference from Checkpoint

```bash
CUDA_VISIBLE_DEVICES=0 python inference.py \
  --checkpoint ./outputs/final_model \
  --image photo.jpg \
  --prompt "Describe this image in detail."
```

### Export to HuggingFace Format

Exports the trained model (merged LoRA + dequantized weights) to a self-contained HuggingFace-compatible directory with sharded safetensors and custom modeling code:

```bash
CUDA_VISIBLE_DEVICES=0 python export.py \
  --checkpoint ./outputs/final_model \
  --output_dir ./outputs/hf_final_model
```

The exported model is fully self-contained — it includes embedded vision and LLM configs, so it loads without the original model directories.

### Test Exported Model

```bash
# Single image
CUDA_VISIBLE_DEVICES=0 python test.py \
  --model_dir ./outputs/hf_final_model \
  --image photo.jpg

# Batch test on COCO images (loads model once)
CUDA_VISIBLE_DEVICES=0 python test.py \
  --model_dir ./outputs/hf_final_model \
  --batch_test --num_images 10
```

## Key Technical Details

### MXFP4 Dequantization for ROCm

GPT-OSS-20B ships with MXFP4 (Microscaling FP4) quantized expert weights. The native MXFP4 Triton kernels work for inference on ROCm (after triton 3.6.x + `num_sms()` patching), but **do not implement autograd backward pass** — the expert MLP output has `requires_grad=False`, breaking gradient flow during training. This project implements manual MXFP4-to-bf16 dequantization:

1. Loads raw `_blocks` (uint8 packed FP4) and `_scales` (E8M0) tensors
2. Unpacks uint8 into two 4-bit nibbles, decodes E2M1 format
3. Applies E8M0 scale factors
4. Transposes expert weight layout (`[experts, out, in]` -> `[experts, in, out]`)

The dequantized model is ~42 GB in bf16 (vs ~13 GB in MXFP4), but this is required for proper gradient flow through the MoE expert layers.

### Optimized Model Loading

The exported model uses meta-device instantiation and shard-by-shard GPU loading:

- Model shells created on `torch.device("meta")` — zero memory, ~0.1s
- Safetensors loaded one shard at a time (~5 GB each), transferred directly to GPU
- Peak CPU memory: ~5 GB (vs ~84 GB with naive loading)
- Total load time: ~19 seconds

### PseudoDeepStack

Extracts intermediate features from SigLIP2 encoder layers {8, 17, 26}, concatenates along the hidden dimension (3 x 1152 = 3456), then projects to the LLM's hidden dimension (2880) via a 2-layer MLP with GELU activation. This captures multi-scale visual features compared to using only the final layer output.

### GPT-OSS Dual Stop Tokens

GPT-OSS uses two distinct termination tokens: `<|end|>` (ID 200007, end-of-turn delimiter) and `<|return|>` (ID 200002, true end-of-generation). During training, intermediate assistant turns end with `<|end|>` while the final turn ends with `<|return|>`. Both tokens are set as stop IDs during generation to ensure the model stops cleanly at the first turn boundary, preventing multi-turn hallucination.

## Example Output

**Image:** COCO 000000039769 (two cats on a couch)

**Prompt:** "Describe this image in detail."

**Response:** "The image features two cats, a brown tabby and a black and white one, peacefully sleeping on a red blanket placed on a couch. The cats are laying side by side, one near the center and the other closer to the left side of the blanket. In addition to the cats and the blanket, there is a remote control lying on the couch near the cats, likely belonging to a TV or another electronic device in the room."

## Known Limitations

- **MXFP4 dequantization increases memory** — 20B model uses ~42 GB in bf16 vs ~13 GB in MXFP4; required for training because native MXFP4 Triton kernels lack autograd backward support
- **Single-GPU only** — no distributed training support yet (FSDP/DeepSpeed planned)
- **Fixed 384x384 resolution** — no dynamic resolution or tile-based processing
- **No text/OCR recognition** — training data (LLaVA-Instruct-150K) lacks OCR tasks and 384x384 resolution is too coarse for reading small text in images
- **No automated evaluation** — only qualitative testing; benchmarks (VQAv2, TextVQA, POPE) not yet integrated
- **No training resumption** — must restart from scratch if interrupted
- **LoRA limited to attention layers** — expert MLP weights use batched 3D tensors in a custom module, not `nn.Linear`, so PEFT cannot wrap them

## License

This project is provided as-is for research and educational purposes.
