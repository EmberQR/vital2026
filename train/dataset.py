import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import Dict, List, Any


class VITALDataset(Dataset):

    def __init__(
        self,
        json_path: str,
        split: str = "train",
        max_samples: int = None,
        max_latent_steps: int = None,
    ):
        self.samples = []
        paths = [p.strip() for p in json_path.split(",")]
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            src = os.path.basename(os.path.dirname(p))
            for s in data:
                s["_source"] = src
            self.samples.extend(data)

        if split:
            self.samples = [s for s in self.samples if s.get("split", "train") == split]

        self.samples = [
            s for s in self.samples
            if s.get("visual_feature_path")
            and s["latent_steps"] > 0
            and os.path.exists(s["visual_feature_path"])
        ]

        if max_latent_steps is not None:
            self.samples = [
                s for s in self.samples if s["latent_steps"] <= max_latent_steps
            ]

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        pt_data = torch.load(sample["visual_feature_path"], weights_only=False)
        roi_feature = pt_data["roi_feature"]

        return {
            "id": sample["id"],
            "image": image,
            "conversations": sample["conversations"],
            "latent_steps": sample["latent_steps"],
            "text_reasoning_chain": sample["text_reasoning_chain"],
            "roi_feature": roi_feature,
        }


class VITALDataCollator:

    def __init__(
        self,
        processor,
        tokenizer,
        latent_token_id: int,
        max_explain_len: int = 128,
    ):
        self.processor = processor
        self.tokenizer = tokenizer
        self.latent_token_id = latent_token_id
        self.max_explain_len = max_explain_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_mm_token_type_ids = []
        batch_labels = []
        batch_pixel_values = []
        batch_image_grid_thw = []
        batch_text_explain_labels = []
        batch_visual_targets = []
        batch_latent_steps = []

        for sample in batch:
            result = self._process_single(sample)
            batch_input_ids.append(result["input_ids"])
            batch_attention_mask.append(result["attention_mask"])
            if result["mm_token_type_ids"] is not None:
                batch_mm_token_type_ids.append(result["mm_token_type_ids"])
            batch_labels.append(result["labels"])
            if result["pixel_values"] is not None:
                batch_pixel_values.append(result["pixel_values"])
            if result["image_grid_thw"] is not None:
                batch_image_grid_thw.append(result["image_grid_thw"])
            batch_text_explain_labels.append(result["text_explain_labels"])
            batch_visual_targets.append(result["visual_target_features"])
            batch_latent_steps.append(result["latent_steps"])

        max_len = max(ids.shape[0] for ids in batch_input_ids)
        padded_input_ids = []
        padded_attention_mask = []
        padded_mm_token_type_ids = []
        padded_labels = []

        pad_id = self.tokenizer.pad_token_id or 0
        for i, (ids, mask, labels) in enumerate(
            zip(batch_input_ids, batch_attention_mask, batch_labels)
        ):
            pad_len = max_len - ids.shape[0]
            padded_input_ids.append(
                torch.cat([ids, torch.full((pad_len,), pad_id, dtype=torch.long)])
            )
            padded_attention_mask.append(
                torch.cat([mask, torch.zeros(pad_len, dtype=torch.long)])
            )
            padded_labels.append(
                torch.cat([labels, torch.full((pad_len,), -100, dtype=torch.long)])
            )
            if batch_mm_token_type_ids:
                mmt = batch_mm_token_type_ids[i]
                padded_mm_token_type_ids.append(
                    torch.cat([mmt, torch.zeros(pad_len, dtype=torch.long)])
                )

        input_ids = torch.stack(padded_input_ids)
        attention_mask = torch.stack(padded_attention_mask)
        labels = torch.stack(padded_labels)

        max_k = max(batch_latent_steps)
        text_explain_labels = torch.full(
            (len(batch), max_k, self.max_explain_len), -100, dtype=torch.long
        )
        for i, tel in enumerate(batch_text_explain_labels):
            k = tel.shape[0]
            l = min(tel.shape[1], self.max_explain_len)
            text_explain_labels[i, :k, :l] = tel[:, :l]

        vision_dim = batch_visual_targets[0].shape[-1]
        visual_target_features = torch.zeros(len(batch), max_k, vision_dim)
        for i, vt in enumerate(batch_visual_targets):
            k = vt.shape[0]
            visual_target_features[i, :k, :] = vt

        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "latent_steps": max_k,
            "latent_token_id": self.latent_token_id,
            "text_explain_labels": text_explain_labels,
            "visual_target_features": visual_target_features,
        }

        if padded_mm_token_type_ids:
            out["mm_token_type_ids"] = torch.stack(padded_mm_token_type_ids)
        if batch_pixel_values:
            out["pixel_values"] = torch.cat(batch_pixel_values, dim=0)
        if batch_image_grid_thw:
            out["image_grid_thw"] = torch.cat(batch_image_grid_thw, dim=0)

        return out

    def _process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        conversations = sample["conversations"]
        image = sample["image"]
        latent_steps = sample["latent_steps"]
        reasoning_chain = sample["text_reasoning_chain"]
        roi_feature = sample["roi_feature"]

        user_msg = conversations[0]["value"]
        assistant_msg = conversations[1]["value"]
        clean_assistant_msg = assistant_msg.replace("<latent>", "").strip()

        messages = [
            {"role": "user", "content": []},
            {"role": "assistant", "content": [{"type": "text", "text": clean_assistant_msg}]},
        ]

        if "<image>" in user_msg:
            text_part = user_msg.replace("<image>", "").strip()
            messages[0]["content"].append({"type": "image", "image": image})
            if text_part:
                messages[0]["content"].append({"type": "text", "text": text_part})
        else:
            messages[0]["content"].append({"type": "text", "text": user_msg})

        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
        )

        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        mm_token_type_ids = inputs.get("mm_token_type_ids", None)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.squeeze(0)
        pixel_values = inputs.get("pixel_values", None)
        image_grid_thw = inputs.get("image_grid_thw", None)

        user_only_inputs = self.processor.apply_chat_template(
            [messages[0]], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        assistant_start_pos = user_only_inputs["input_ids"].shape[1]

        latent_tokens = torch.full(
            (latent_steps,), self.latent_token_id, dtype=torch.long
        )
        new_input_ids = torch.cat([
            input_ids[:assistant_start_pos],
            latent_tokens,
            input_ids[assistant_start_pos:],
        ])
        new_attention_mask = torch.cat([
            attention_mask[:assistant_start_pos],
            torch.ones(latent_steps, dtype=torch.long),
            attention_mask[assistant_start_pos:],
        ])

        new_mm_token_type_ids = None
        if mm_token_type_ids is not None:
            new_mm_token_type_ids = torch.cat([
                mm_token_type_ids[:assistant_start_pos],
                torch.zeros(latent_steps, dtype=torch.long),
                mm_token_type_ids[assistant_start_pos:],
            ])

        labels = torch.full_like(new_input_ids, -100)
        answer_start = assistant_start_pos + latent_steps
        labels[answer_start:] = new_input_ids[answer_start:]

        text_explain_labels_list = []
        for step_text in reasoning_chain[:latent_steps]:
            step_ids = self.tokenizer.encode(step_text, add_special_tokens=False)
            step_tensor = torch.tensor(step_ids, dtype=torch.long)
            if len(step_tensor) > self.max_explain_len:
                step_tensor = step_tensor[: self.max_explain_len]
            else:
                pad = torch.full(
                    (self.max_explain_len - len(step_tensor),), -100, dtype=torch.long
                )
                step_tensor = torch.cat([step_tensor, pad])
            text_explain_labels_list.append(step_tensor)

        while len(text_explain_labels_list) < latent_steps:
            text_explain_labels_list.append(
                torch.full((self.max_explain_len,), -100, dtype=torch.long)
            )
        text_explain_labels = torch.stack(text_explain_labels_list)

        visual_target_features = roi_feature.unsqueeze(0).expand(latent_steps, -1).clone()

        return {
            "input_ids": new_input_ids,
            "attention_mask": new_attention_mask,
            "mm_token_type_ids": new_mm_token_type_ids,
            "labels": labels,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "latent_steps": latent_steps,
            "text_explain_labels": text_explain_labels,
            "visual_target_features": visual_target_features,
        }
