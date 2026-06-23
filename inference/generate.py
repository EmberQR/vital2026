import os
import sys
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import VITALGenerator
from inference.constrained_decode import decode_yes_no, decode_single_choice, decode_multi_choice


class VITALInference:

    def __init__(
        self,
        base_model_path: str,
        vital_checkpoint: str = None,
        latent_token_id: int = 151600,
        device: str = "cuda:0",
    ):
        self.device = device
        self.latent_token_id = latent_token_id
        self.processor = AutoProcessor.from_pretrained(base_model_path)

        if vital_checkpoint is not None:
            self.model = self._load_vital(base_model_path, vital_checkpoint)
        else:
            from transformers import AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(
                base_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to(device).eval()

    def _load_vital(self, base_model_path: str, checkpoint_path: str):
        model = VITALGenerator.from_pretrained(
            base_model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(self.device)

        decoder_path = os.path.join(checkpoint_path, "text_decoder")
        if os.path.exists(decoder_path):
            model.auxiliary_text_decoder = AutoModelForCausalLM.from_pretrained(
                decoder_path, torch_dtype=torch.bfloat16
            ).to(self.device)
            model.decoder_pj_in = nn.Linear(
                model.hidden_size, model.auxiliary_text_decoder.config.hidden_size
            ).to(self.device)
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

    def generate(
        self,
        image_path: str,
        question: str,
        latent_steps: int = 0,
        max_new_tokens: int = 256,
        constrained: str = None,
    ) -> str:
        image = Image.open(image_path).convert("RGB")

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ]}]

        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        if latent_steps == 0:
            return self._generate_standard(inputs, max_new_tokens)

        return self._generate_with_latent(inputs, latent_steps, max_new_tokens, constrained)

    def _generate_standard(self, inputs, max_new_tokens: int) -> str:
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _generate_with_latent(
        self, inputs, latent_steps: int, max_new_tokens: int, constrained: str = None
    ) -> str:
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        device = input_ids.device

        latent_tokens = torch.full(
            (1, latent_steps), self.latent_token_id, dtype=torch.long, device=device
        )
        input_ids_wl = torch.cat([input_ids, latent_tokens], dim=1)
        attn_wl = torch.cat([
            attention_mask,
            torch.ones(1, latent_steps, dtype=torch.long, device=device),
        ], dim=1)

        mm_tt = inputs.get("mm_token_type_ids", None)
        if mm_tt is not None:
            mm_tt = torch.cat([
                mm_tt,
                torch.zeros(1, latent_steps, dtype=torch.long, device=device),
            ], dim=1)

        latent_indices = (input_ids_wl == self.latent_token_id).nonzero(as_tuple=False)
        first_latent_pos = latent_indices[:, 1].min().item()

        with torch.no_grad():
            full_out = self.model.model(
                input_ids=input_ids_wl,
                attention_mask=attn_wl,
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

        kv_cache = prefix_kv
        for step_idx in range(latent_steps):
            curr_pos_val = first_latent_pos + step_idx
            curr_pos_ids = torch.tensor(
                [[[curr_pos_val]]], device=device
            ).expand(3, 1, 1)
            if rope_deltas is not None:
                curr_pos_ids = curr_pos_ids + rope_deltas
            curr_attn_mask = attn_wl[:, : first_latent_pos + step_idx + 1]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                step_out = self.model.model.language_model(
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
            latent_embd = step_out.hidden_states[-1][:, -1:, :]

        if constrained is not None:
            first_logits = self.model.lm_head(latent_embd).squeeze()
            tokenizer = self.processor.tokenizer
            if constrained == "yes_no":
                return decode_yes_no(first_logits, tokenizer)
            elif constrained == "single_choice":
                return decode_single_choice(first_logits, tokenizer)
            elif constrained == "multi_choice":
                return decode_multi_choice(first_logits, tokenizer)

        return self._autoregressive_generate(latent_embd, kv_cache, attn_wl, first_latent_pos, latent_steps, rope_deltas, max_new_tokens)

    def _autoregressive_generate(
        self, latent_embd, kv_cache, attn_wl, first_latent_pos, latent_steps, rope_deltas, max_new_tokens
    ):
        device = latent_embd.device
        tokenizer = self.processor.tokenizer
        generated_ids = []
        current_embd = latent_embd

        for gen_step in range(max_new_tokens):
            logits = self.model.lm_head(current_embd)
            next_token_id = logits[:, -1, :].argmax(dim=-1)

            if next_token_id.item() == tokenizer.eos_token_id:
                break
            generated_ids.append(next_token_id.item())

            next_embd = self.model.model.get_input_embeddings()(next_token_id.unsqueeze(0))

            curr_pos_val = first_latent_pos + latent_steps + gen_step
            curr_pos_ids = torch.tensor(
                [[[curr_pos_val]]], device=device
            ).expand(3, 1, 1)
            if rope_deltas is not None:
                curr_pos_ids = curr_pos_ids + rope_deltas

            curr_len = first_latent_pos + latent_steps + gen_step + 1
            curr_attn = torch.ones(1, curr_len, dtype=torch.long, device=device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                step_out = self.model.model.language_model(
                    input_ids=None,
                    inputs_embeds=next_embd,
                    position_ids=curr_pos_ids,
                    attention_mask=curr_attn,
                    past_key_values=kv_cache,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )
            kv_cache = step_out.past_key_values
            current_embd = step_out.hidden_states[-1][:, -1:, :]

        return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--latent_steps", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--constrained", type=str, default=None,
                        choices=["yes_no", "single_choice", "multi_choice"])
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    engine = VITALInference(
        base_model_path=args.base_model,
        vital_checkpoint=args.checkpoint,
    )

    answer = engine.generate(
        image_path=args.image,
        question=args.question,
        latent_steps=args.latent_steps,
        max_new_tokens=args.max_new_tokens,
        constrained=args.constrained,
    )

    print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
