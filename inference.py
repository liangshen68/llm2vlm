"""Inference script: run image-to-text inference from a trained VLM checkpoint."""

import argparse
import os

import torch
from PIL import Image

from config import VLMConfig
from model import LLM2VLM


IMAGE_TOKEN = "<image>"
NUM_IMAGE_TOKENS = 729


def prepare_input(model: LLM2VLM, image_path: str, prompt: str, device: torch.device):
    """Prepare image and text inputs for generation."""
    # Process image
    image = Image.open(image_path).convert("RGB")
    pixel_values = model.image_processor(images=image, return_tensors="pt")["pixel_values"]
    pixel_values = pixel_values.to(device, dtype=torch.bfloat16)

    # Build prompt with image tokens and chat template
    # Insert image token placeholders into the user message
    image_placeholder = IMAGE_TOKEN * NUM_IMAGE_TOKENS
    user_content = f"{image_placeholder}\n{prompt}"

    # Format as GPT-OSS chat
    chat_text = (
        f"<|start|>system<|message|>You are a helpful vision-language assistant.<|end|>"
        f"<|start|>user<|message|>{user_content}<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>"
    )

    input_ids = model.tokenizer.encode(chat_text, add_special_tokens=False, return_tensors="pt")
    input_ids = input_ids.to(device)

    attention_mask = torch.ones_like(input_ids)
    image_token_mask = (input_ids == model.config.image_token_id)

    return pixel_values, input_ids, attention_mask, image_token_mask


def run_inference(
    checkpoint_dir: str,
    image_path: str,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    """Load checkpoint and generate response."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model from checkpoint
    print(f"Loading model from {checkpoint_dir}...")
    model = LLM2VLM.load_from_checkpoint(checkpoint_dir, device=str(device))
    model.vision_extractor.to(device)
    model.projector.to(device)
    model.eval()

    # Prepare inputs
    pixel_values, input_ids, attention_mask, image_token_mask = prepare_input(
        model, image_path, prompt, device
    )

    print(f"Image: {image_path}")
    print(f"Prompt: {prompt}")
    print(f"Input tokens: {input_ids.shape[1]}")
    print(f"Image tokens: {image_token_mask.sum().item()}")
    print()

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_token_mask=image_token_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    # Decode — only the generated tokens (skip the input)
    generated_ids = output_ids[0]  # single sample
    response = model.tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(f"Response: {response}")
    return response


def main():
    parser = argparse.ArgumentParser(description="LLM2VLM Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--prompt", type=str, default="Describe this image in detail.", help="Text prompt")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    args = parser.parse_args()

    run_inference(
        checkpoint_dir=args.checkpoint,
        image_path=args.image,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )


if __name__ == "__main__":
    main()
