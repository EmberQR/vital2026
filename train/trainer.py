import os
import torch
from transformers import Trainer, TrainerCallback, AutoModelForCausalLM


class VITALTrainer(Trainer):

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        device = next(model.parameters()).device

        forward_kwargs = {
            "input_ids": inputs["input_ids"].to(device),
            "attention_mask": inputs["attention_mask"].to(device),
            "labels": inputs["labels"].to(device),
            "latent_steps": inputs["latent_steps"],
            "latent_token_id": inputs["latent_token_id"],
            "text_explain_labels": inputs["text_explain_labels"].to(device),
            "visual_target_features": inputs["visual_target_features"].to(device).to(torch.bfloat16),
        }
        if "pixel_values" in inputs:
            forward_kwargs["pixel_values"] = inputs["pixel_values"].to(device).to(torch.bfloat16)
        if "image_grid_thw" in inputs:
            forward_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)
        if "mm_token_type_ids" in inputs:
            forward_kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"].to(device)

        outputs = model(**forward_kwargs)
        loss = outputs.loss

        if hasattr(outputs, "task_loss") and self.state.global_step % self.args.logging_steps == 0:
            self.log({
                "loss/task": outputs.task_loss.item(),
                "loss/text": outputs.text_loss.item(),
                "loss/visual": outputs.visual_loss.item(),
            })

        return (loss, outputs) if return_outputs else loss


class CheckpointDecoderCallback(TrainerCallback):

    def __init__(self, model_ref):
        self.model_ref = model_ref

    def on_save(self, args, state, control, **kwargs):
        if int(os.environ.get("LOCAL_RANK", 0)) != 0:
            return
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        model = self.model_ref
        base_model = model.base_model.model if hasattr(model, "base_model") else model
        if base_model.auxiliary_text_decoder is not None:
            decoder_dir = os.path.join(ckpt_dir, "text_decoder")
            os.makedirs(decoder_dir, exist_ok=True)
            base_model.auxiliary_text_decoder.save_pretrained(decoder_dir)


def save_all(model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    aux_state = {}
    for name, param in model.named_parameters():
        if "visual_projector" in name or "decoder_pj" in name:
            aux_state[name] = param.cpu()
    torch.save(aux_state, os.path.join(output_dir, "auxiliary_modules.pt"))

    base_model = model.base_model.model if hasattr(model, "base_model") else model
    if base_model.auxiliary_text_decoder is not None:
        decoder_dir = os.path.join(output_dir, "text_decoder")
        os.makedirs(decoder_dir, exist_ok=True)
        base_model.auxiliary_text_decoder.save_pretrained(decoder_dir)
