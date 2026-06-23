import os
import sys
import argparse
import torch
from transformers import AutoProcessor, AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType, load_peft_weights, set_peft_model_state_dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import VITALGenerator
from train.dataset import VITALDataset, VITALDataCollator
from train.trainer import VITALTrainer, CheckpointDecoderCallback, save_all


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--decoder_path", type=str, required=True)
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_explain_len", type=int, default=128)

    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--epochs_phase1", type=int, default=5)
    parser.add_argument("--epochs_phase2", type=int, default=5)
    parser.add_argument("--epochs_phase3", type=int, default=10)

    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--bf16", action="store_true", default=True)

    parser.add_argument("--lambda_text", type=float, default=1.0)
    parser.add_argument("--lambda_visual", type=float, default=0.1)
    parser.add_argument("--latent_token_id", type=int, default=151600)

    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--eval_steps", type=int, default=500)

    return parser.parse_args()


def build_model(args):
    processor = AutoProcessor.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    model = VITALGenerator.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.init_auxiliary_decoder(
        decoder_name_or_path=args.decoder_path, torch_dtype=torch.bfloat16
    )
    model.lambda_text = args.lambda_text
    model.lambda_visual = args.lambda_visual

    for param in model.parameters():
        param.requires_grad = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        exclude_modules=".*auxiliary_text_decoder.*",
        modules_to_save=["visual_projector", "decoder_pj_in", "decoder_pj_out"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    for name, param in model.named_parameters():
        if "auxiliary_text_decoder" in name or "visual_projector" in name or "decoder_pj" in name:
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    return model, processor, tokenizer


def run_phase(phase_name, model, processor, tokenizer, args, num_epochs, max_latent_steps, phase_dir):
    print(f"\n{'=' * 60}")
    print(f" {phase_name}: {num_epochs} epochs, max_latent_steps={max_latent_steps or 'all'}")
    print(f"{'=' * 60}")

    train_dataset = VITALDataset(
        json_path=args.train_json, split="train",
        max_samples=args.max_samples, max_latent_steps=max_latent_steps,
    )
    eval_dataset = VITALDataset(
        json_path=args.train_json, split="val",
        max_samples=min(args.max_samples, 200) if args.max_samples else None,
        max_latent_steps=max_latent_steps,
    )
    collator = VITALDataCollator(
        processor=processor, tokenizer=tokenizer,
        latent_token_id=args.latent_token_id, max_explain_len=args.max_explain_len,
    )

    training_args = TrainingArguments(
        output_dir=phase_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        report_to="none",
        ddp_find_unused_parameters=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        per_device_eval_batch_size=args.per_device_train_batch_size,
    )

    decoder_cb = CheckpointDecoderCallback(model_ref=model)
    trainer = VITALTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[decoder_cb],
    )

    print(f"  Train: {len(train_dataset)}, Val: {len(eval_dataset)}")

    final_dir = os.path.join(phase_dir, "final")
    if os.path.isdir(final_dir):
        print(f"  {phase_name} already completed, skipping.")
        _resume_from_final(model, final_dir)
        return

    resume_ckpt = None
    if os.path.isdir(phase_dir):
        ckpts = [d for d in os.listdir(phase_dir) if d.startswith("checkpoint-")]
        if ckpts:
            latest = max(ckpts, key=lambda x: int(x.split("-")[1]))
            resume_ckpt = os.path.join(phase_dir, latest)
            _resume_decoder(model, resume_ckpt)

    trainer.train(resume_from_checkpoint=resume_ckpt)

    trainer.save_model(final_dir)
    save_all(model, final_dir)
    print(f"  {phase_name} done -> {final_dir}")


def _resume_from_final(model, final_dir):
    decoder_dir = os.path.join(final_dir, "text_decoder")
    if os.path.isdir(decoder_dir):
        base_model = model.base_model.model if hasattr(model, "base_model") else model
        base_model.auxiliary_text_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_dir, torch_dtype=torch.bfloat16
        )
        for p in base_model.auxiliary_text_decoder.parameters():
            p.requires_grad = True

    if os.path.exists(os.path.join(final_dir, "adapter_model.safetensors")):
        adapters_weights = load_peft_weights(final_dir)
        set_peft_model_state_dict(model, adapters_weights)

    aux_path = os.path.join(final_dir, "auxiliary_modules.pt")
    if os.path.exists(aux_path):
        base_model = model.base_model.model if hasattr(model, "base_model") else model
        aux_state = torch.load(aux_path, map_location="cpu")
        base_model.load_state_dict(aux_state, strict=False)


def _resume_decoder(model, ckpt_dir):
    decoder_dir = os.path.join(ckpt_dir, "text_decoder")
    if os.path.isdir(decoder_dir):
        base_model = model.base_model.model if hasattr(model, "base_model") else model
        base_model.auxiliary_text_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_dir, torch_dtype=torch.bfloat16
        )
        for p in base_model.auxiliary_text_decoder.parameters():
            p.requires_grad = True


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("VITAL Curriculum Training")
    print("=" * 60)

    model, processor, tokenizer = build_model(args)

    if args.epochs_phase1 > 0:
        run_phase(
            "Phase 1 (K=1)", model, processor, tokenizer, args,
            num_epochs=args.epochs_phase1, max_latent_steps=1,
            phase_dir=os.path.join(args.output_dir, "phase1"),
        )

    if args.epochs_phase2 > 0:
        run_phase(
            "Phase 2 (K<=2)", model, processor, tokenizer, args,
            num_epochs=args.epochs_phase2, max_latent_steps=2,
            phase_dir=os.path.join(args.output_dir, "phase2"),
        )

    if args.epochs_phase3 > 0:
        run_phase(
            "Phase 3 (all K)", model, processor, tokenizer, args,
            num_epochs=args.epochs_phase3, max_latent_steps=None,
            phase_dir=os.path.join(args.output_dir, "phase3"),
        )

    final_dir = os.path.join(args.output_dir, "final")
    if not os.path.exists(final_dir):
        last_phase = "phase3" if args.epochs_phase3 > 0 else (
            "phase2" if args.epochs_phase2 > 0 else "phase1"
        )
        src = os.path.join(args.output_dir, last_phase, "final")
        if os.path.exists(src):
            os.symlink(os.path.abspath(src), final_dir)

    print("Curriculum training complete.")


if __name__ == "__main__":
    main()
