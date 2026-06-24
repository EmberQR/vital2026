"""
Command-line tool for interpreting latent reasoning content.

Decodes the latent hidden states into both text (via auxiliary decoder)
and visual heatmaps (via visual projector + vision encoder similarity).

Usage:
    python -m decoder.interpret \
        --base_model /path/to/Qwen3-VL-8B \
        --checkpoint /path/to/vital_final \
        --vision_encoder /path/to/MedSigLIP \
        --image /path/to/image.png \
        --question "Is there cardiomegaly?" \
        --latent_steps 2 \
        --output_dir ./interpretation_output \
        --gpu 0
"""

import os
import sys
import argparse
import json

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import VITALGenerator
from decoder.decode_text import decode_latent_to_text
from decoder.decode_visual import decode_latent_to_heatmap


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vision_encoder", type=str, required=True,
                        help="Path to SigLIP/MedSigLIP for visual decoding")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--latent_steps", type=int, default=2)
    parser.add_argument("--latent_token_id", type=int, default=151600)
    parser.add_argument("--output_dir", type=str, default="./interpretation_output")
    parser.add_argument("--max_decode_tokens", type=int, default=128)
    parser.add_argument("--gpu", type=str, default="0")
    return parser.parse_args()


def load_model(base_model_path, checkpoint_path, device):
    model = VITALGenerator.from_pretrained(
        base_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)

    decoder_path = os.path.join(checkpoint_path, "text_decoder")
    if os.path.exists(decoder_path):
        model.auxiliary_text_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_path, torch_dtype=torch.bfloat16
        ).to(device)
        model.decoder_pj_in = nn.Linear(
            model.hidden_size, model.auxiliary_text_decoder.config.hidden_size
        ).to(device)
        model.decoder_pj_out = nn.Identity()
        for p in model.auxiliary_text_decoder.parameters():
            p.requires_grad = False

    if os.path.exists(os.path.join(checkpoint_path, "adapter_model.safetensors")):
        model = PeftModel.from_pretrained(model, checkpoint_path)
        model = model.merge_and_unload()

    aux_path = os.path.join(checkpoint_path, "auxiliary_modules.pt")
    if os.path.exists(aux_path):
        aux_state = torch.load(aux_path, map_location="cpu", weights_only=True)
        cleaned = {}
        for k, v in aux_state.items():
            clean_k = k.replace("base_model.model.", "").replace("base_model.", "")
            clean_k = clean_k.replace("modules_to_save.default.", "")
            cleaned[clean_k] = v
        model.load_state_dict(cleaned, strict=False)

    model.eval()
    return model


def extract_latent_hidden_states(model, inputs, latent_steps, latent_token_id):
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    device = input_ids.device

    latent_tokens = torch.full(
        (1, latent_steps), latent_token_id, dtype=torch.long, device=device
    )
    input_ids = torch.cat([input_ids, latent_tokens], dim=1)
    attention_mask = torch.cat([
        attention_mask,
        torch.ones(1, latent_steps, dtype=torch.long, device=device),
    ], dim=1)

    mm_tt = inputs.get("mm_token_type_ids", None)
    if mm_tt is not None:
        mm_tt = torch.cat([
            mm_tt, torch.zeros(1, latent_steps, dtype=torch.long, device=device)
        ], dim=1)

    latent_indices = (input_ids == latent_token_id).nonzero(as_tuple=False)
    first_latent_pos = latent_indices[:, 1].min().item()

    with torch.no_grad():
        full_out = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            mm_token_type_ids=mm_tt,
            past_key_values=None,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

    full_hidden = full_out.hidden_states[-1]
    full_kv = full_out.past_key_values
    rope_deltas = full_out.rope_deltas

    prefix_kv = full_kv.crop(first_latent_pos)
    latent_embd = full_hidden[:, first_latent_pos - 1 : first_latent_pos, :]

    latent_hidden_list = []
    kv_cache = prefix_kv

    for step_idx in range(latent_steps):
        curr_pos_val = first_latent_pos + step_idx
        curr_pos_ids = torch.tensor(
            [[[curr_pos_val]]], device=device
        ).expand(3, 1, 1)
        if rope_deltas is not None:
            curr_pos_ids = curr_pos_ids + rope_deltas

        curr_attn_mask = attention_mask[:, : first_latent_pos + step_idx + 1]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            step_out = model.model.language_model(
                input_ids=None,
                inputs_embeds=latent_embd,
                position_ids=curr_pos_ids,
                attention_mask=curr_attn_mask,
                past_key_values=kv_cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

        kv_cache = step_out.past_key_values
        step_hidden = step_out.hidden_states[-1][:, -1:, :]
        latent_hidden_list.append(step_hidden)
        latent_embd = step_hidden

    return torch.cat(latent_hidden_list, dim=1)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = "cuda:0"
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading model...")
    model = load_model(args.base_model, args.checkpoint, device)
    processor = AutoProcessor.from_pretrained(args.base_model)

    image = Image.open(args.image).convert("RGB")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": args.question},
    ]}]

    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
    }

    print(f"Extracting latent hidden states (K={args.latent_steps})...")
    latent_hidden = extract_latent_hidden_states(
        model, inputs, args.latent_steps, args.latent_token_id
    )
    print(f"  Shape: {latent_hidden.shape}")

    print("\n--- Text Decoding ---")
    texts = decode_latent_to_text(
        model, latent_hidden, processor.tokenizer, max_new_tokens=args.max_decode_tokens
    )
    for i, text in enumerate(texts):
        print(f"  Step {i + 1}: {text}")

    print("\n--- Visual Decoding ---")
    heatmap_dir = os.path.join(args.output_dir, "heatmaps")
    heatmaps, projected = decode_latent_to_heatmap(
        model, latent_hidden, image,
        vision_encoder_path=args.vision_encoder,
        save_dir=heatmap_dir,
        device=device,
    )
    print(f"  Heatmaps saved to: {heatmap_dir}")
    print(f"  Projected features: {projected.shape}")

    results = {
        "image": args.image,
        "question": args.question,
        "latent_steps": args.latent_steps,
        "decoded_texts": texts,
        "heatmap_dir": heatmap_dir,
    }
    results_path = os.path.join(args.output_dir, "interpretation.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
