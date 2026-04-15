"""Test inference from an exported HF-ready VLM model."""

import argparse
import os
import sys
import json

import torch
from PIL import Image
from transformers import AutoTokenizer, AutoImageProcessor


IMAGE_TOKEN = "<image>"
NUM_IMAGE_TOKENS = 729


def load_exported_model(model_dir: str):
    """Load the exported HF-ready model."""
    # Add model dir to path for trust_remote_code imports
    sys.path.insert(0, model_dir)

    from configuration_llm2vlm import LLM2VLMConfig
    from modeling_llm2vlm import LLM2VLMForConditionalGeneration

    print(f"Loading exported model from {model_dir}...")
    model = LLM2VLMForConditionalGeneration.from_pretrained(model_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(model_dir)

    # Load config for image_token_id
    with open(os.path.join(model_dir, "config.json")) as f:
        config = json.load(f)

    image_token_id = config.get("image_token_id")

    return model, tokenizer, image_processor, image_token_id


def run_inference(
    model,
    tokenizer,
    image_processor,
    image_token_id,
    device,
    image_path: str,
    prompt: str = "Describe this image in detail.",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    """Run inference on a single image using an already-loaded model."""
    # Process image
    image = Image.open(image_path).convert("RGB")
    pixel_values = image_processor(images=image, return_tensors="pt")["pixel_values"]
    pixel_values = pixel_values.to(device, dtype=torch.bfloat16)

    # Build input with image tokens and chat template
    image_placeholder = IMAGE_TOKEN * NUM_IMAGE_TOKENS
    user_content = f"{image_placeholder}\n{prompt}"

    chat_text = (
        f"<|start|>system<|message|>You are a helpful vision-language assistant.<|end|>"
        f"<|start|>user<|message|>{user_content}<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>"
    )

    input_ids = tokenizer.encode(chat_text, add_special_tokens=False, return_tensors="pt")
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)
    image_token_mask = (input_ids == image_token_id)

    print(f"Image: {image_path}")
    print(f"Prompt: {prompt}")
    print(f"Input tokens: {input_ids.shape[1]}")
    print(f"Image tokens: {image_token_mask.sum().item()}")
    print()

    # Generate
    with torch.no_grad():
        embed_layer = model.language_model.model.embed_tokens
        inputs_embeds = embed_layer(input_ids)

        vision_features = model.get_vision_features(pixel_values)
        vision_features = vision_features.to(inputs_embeds.dtype)

        for i in range(input_ids.shape[0]):
            img_positions = image_token_mask[i].nonzero(as_tuple=True)[0]
            if len(img_positions) > 0:
                n = min(len(img_positions), vision_features.shape[1])
                inputs_embeds[i, img_positions[:n]] = vision_features[i, :n]

        # Stop at <|end|> (end-of-turn) or <|return|> (end-of-generation)
        end_token_id = tokenizer.convert_tokens_to_ids("<|end|>")
        stop_ids = [tokenizer.eos_token_id, end_token_id]

        output_ids = model.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=stop_ids,
        )

    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"Response: {response}")
    return response


def run_test(
    model_dir: str,
    image_path: str,
    prompt: str = "Describe this image in detail.",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    """Load model and run inference on a single image."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, image_processor, image_token_id = load_exported_model(model_dir)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return run_inference(
        model, tokenizer, image_processor, image_token_id, device,
        image_path, prompt, max_new_tokens, temperature, top_p,
    )


def batch_test(model_dir: str, image_dir: str, num_images: int = 5):
    """Run batch test on multiple images, loading the model only once."""
    import glob
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))[:num_images]

    if not image_files:
        print(f"No .jpg images found in {image_dir}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, image_processor, image_token_id = load_exported_model(model_dir)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Testing on {len(image_files)} images from {image_dir}")
    print("=" * 60)

    prompts = [
        "Describe this image in detail.",
        "What objects can you see in this image?",
        "What is happening in this image?",
    ]

    for i, image_path in enumerate(image_files):
        prompt = prompts[i % len(prompts)]
        print(f"\n--- Image {i+1}: {os.path.basename(image_path)} ---")
        try:
            run_inference(
                model, tokenizer, image_processor, image_token_id, device,
                image_path, prompt,
            )
        except Exception as e:
            print(f"Error: {e}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Test LLM2VLM exported model")
    parser.add_argument("--model_dir", type=str, required=True, help="Path to exported HF-ready model")
    parser.add_argument("--image", type=str, default=None, help="Path to test image")
    parser.add_argument("--prompt", type=str, default="Describe this image in detail.")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--batch_test", action="store_true", help="Run batch test on COCO images")
    parser.add_argument("--image_dir", type=str, default="./datasets/coco2014/train2014",
                        help="Directory of images for batch test")
    parser.add_argument("--num_images", type=int, default=5, help="Number of images for batch test")
    args = parser.parse_args()

    if args.batch_test:
        batch_test(args.model_dir, args.image_dir, args.num_images)
    elif args.image:
        run_test(
            model_dir=args.model_dir,
            image_path=args.image,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        print("Please specify --image or --batch_test")


if __name__ == "__main__":
    main()
