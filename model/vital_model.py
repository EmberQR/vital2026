import torch
import torch.nn as nn
from typing import Optional
from transformers import Qwen3VLForConditionalGeneration, AutoModelForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from .visual_projector import VisualProjector


class VITALGenerator(Qwen3VLForConditionalGeneration):

    def __init__(self, config):
        super().__init__(config)
        self.hidden_size = config.text_config.hidden_size
        self.vision_dim = config.vision_config.hidden_size

        self.auxiliary_text_decoder = None
        self.decoder_pj_in = None
        self.decoder_pj_out = None
        self.visual_projector = VisualProjector(self.hidden_size, self.vision_dim)

        self.text_loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.visual_loss_fct = nn.L1Loss()
        self.lambda_text = 1.0
        self.lambda_visual = 0.1

    def init_auxiliary_decoder(
        self,
        decoder_name_or_path: Optional[str] = None,
        torch_dtype=None,
    ):
        if decoder_name_or_path is None:
            self.auxiliary_text_decoder = None
            self.decoder_pj_in = nn.Identity()
            self.decoder_pj_out = nn.Identity()
            return

        self.auxiliary_text_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_name_or_path, torch_dtype=torch_dtype or torch.bfloat16
        )
        for p in self.auxiliary_text_decoder.parameters():
            p.requires_grad = True

        dh = self.auxiliary_text_decoder.config.hidden_size
        dv = self.auxiliary_text_decoder.config.vocab_size
        mv = self.config.text_config.vocab_size

        self.decoder_pj_in = nn.Linear(self.hidden_size, dh)
        self.decoder_pj_out = nn.Identity() if dv == mv else nn.Linear(dv, mv)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        pixel_values=None,
        image_grid_thw=None,
        video_pixels=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        latent_steps: int = 0,
        latent_token_id: int = -1,
        text_explain_labels=None,
        visual_target_features=None,
        **kwargs,
    ):
        has_latent = False
        if input_ids is not None and latent_token_id > 0:
            has_latent = (input_ids == latent_token_id).any().item()

        if not has_latent:
            kwargs["mm_token_type_ids"] = mm_token_type_ids
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=True,
                return_dict=True,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                video_pixels=video_pixels,
                video_grid_thw=video_grid_thw,
                **kwargs,
            )

        return self._forward_with_latent(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            latent_token_id=latent_token_id,
            text_explain_labels=text_explain_labels,
            visual_target_features=visual_target_features,
        )

    def _forward_with_latent(
        self,
        input_ids,
        attention_mask,
        labels,
        pixel_values,
        image_grid_thw,
        mm_token_type_ids,
        latent_token_id,
        text_explain_labels,
        visual_target_features,
    ):
        batch_size = input_ids.shape[0]
        device = input_ids.device

        latent_indices = (input_ids == latent_token_id).nonzero(as_tuple=False)
        latent_lists = [
            [idx[1].item() for idx in latent_indices if idx[0] == b]
            for b in range(batch_size)
        ]
        max_k = max(len(l) for l in latent_lists)
        if max_k == 0:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True,
                return_dict=True,
            )

        first_latent_pos = min(l[0] for l in latent_lists if l)
        last_latent_pos = max(l[-1] for l in latent_lists if l)
        answer_start = last_latent_pos + 1

        # Step 1: Full forward to get KV cache with multimodal fusion
        full_outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            past_key_values=None,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        full_hidden = full_outputs.hidden_states[-1]
        full_kv = full_outputs.past_key_values
        rope_deltas = full_outputs.rope_deltas

        prefix_kv = full_kv.crop(first_latent_pos)
        latent_embd = full_hidden[:, first_latent_pos - 1 : first_latent_pos, :]

        # Step 2: Iterative latent reasoning
        latent_hidden_list = []
        kv_cache = prefix_kv

        for step_idx in range(max_k):
            curr_pos_val = first_latent_pos + step_idx
            curr_pos_ids = torch.tensor(
                [[[curr_pos_val]]], device=device
            ).expand(3, batch_size, 1)
            if rope_deltas is not None:
                curr_pos_ids = curr_pos_ids + rope_deltas

            curr_seq_len = first_latent_pos + step_idx + 1
            curr_attn_mask = (
                attention_mask[:, :curr_seq_len] if attention_mask is not None else None
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                step_outputs = self.model.language_model(
                    input_ids=None,
                    inputs_embeds=latent_embd,
                    position_ids=curr_pos_ids,
                    attention_mask=curr_attn_mask,
                    past_key_values=kv_cache,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )

            kv_cache = step_outputs.past_key_values
            step_hidden = step_outputs.hidden_states[-1][:, -1:, :]
            latent_hidden_list.append(step_hidden)
            latent_embd = step_hidden

        latent_hidden_states = torch.cat(latent_hidden_list, dim=1)

        # Step 3: Forward answer portion
        task_loss, answer_logits = self._forward_answer(
            input_ids, labels, latent_hidden_states, attention_mask,
            first_latent_pos, max_k, answer_start, rope_deltas, kv_cache,
        )

        # Step 4: Auxiliary losses
        text_loss, visual_loss = self._compute_auxiliary_loss(
            latent_hidden_states, text_explain_labels, visual_target_features
        )
        total_loss = (
            task_loss + self.lambda_text * text_loss + self.lambda_visual * visual_loss
        )

        outputs = CausalLMOutputWithPast(
            loss=total_loss,
            logits=answer_logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )
        outputs.task_loss = task_loss.detach()
        outputs.text_loss = text_loss.detach()
        outputs.visual_loss = visual_loss.detach()
        return outputs

    def _forward_answer(
        self, input_ids, labels, latent_hidden_states, attention_mask,
        first_latent_pos, max_k, answer_start, rope_deltas, kv_cache,
    ):
        batch_size = input_ids.shape[0]
        device = input_ids.device

        if answer_start >= input_ids.shape[1]:
            logits = torch.zeros(
                batch_size, 0, self.config.text_config.vocab_size, device=device
            )
            return torch.tensor(0.0, device=device), logits

        answer_input_ids = input_ids[:, answer_start:]
        answer_embeds = self.model.get_input_embeddings()(answer_input_ids)

        answer_len = answer_embeds.shape[1]
        answer_start_pos = first_latent_pos + max_k
        answer_pos_vals = torch.arange(
            answer_start_pos, answer_start_pos + answer_len, device=device
        )
        answer_pos_ids = answer_pos_vals.view(1, 1, -1).expand(3, batch_size, -1)
        if rope_deltas is not None:
            answer_pos_ids = answer_pos_ids + rope_deltas

        answer_seq_len = first_latent_pos + max_k + answer_len
        answer_attn_mask = (
            attention_mask[:, :answer_seq_len] if attention_mask is not None else None
        )

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            answer_outputs = self.model.language_model(
                input_ids=None,
                inputs_embeds=answer_embeds,
                position_ids=answer_pos_ids,
                attention_mask=answer_attn_mask,
                past_key_values=kv_cache,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )

        answer_logits = self.lm_head(answer_outputs.hidden_states[-1])
        first_answer_logits = self.lm_head(latent_hidden_states[:, -1:, :])
        full_answer_logits = torch.cat(
            [first_answer_logits, answer_logits[:, :-1, :]], dim=1
        )

        if labels is not None:
            answer_labels = labels[:, answer_start:].contiguous()
            task_loss = nn.CrossEntropyLoss(ignore_index=-100)(
                full_answer_logits.reshape(-1, full_answer_logits.size(-1)),
                answer_labels.reshape(-1),
            )
        else:
            task_loss = torch.tensor(0.0, device=device)

        return task_loss, full_answer_logits

    def _compute_auxiliary_loss(
        self, latent_hidden_states, text_explain_labels, visual_target_features
    ):
        device = latent_hidden_states.device
        text_loss = torch.tensor(0.0, device=device)
        visual_loss = torch.tensor(0.0, device=device)

        if text_explain_labels is not None:
            text_loss = self._compute_text_loss(latent_hidden_states, text_explain_labels)

        if visual_target_features is not None:
            projected = self.visual_projector(latent_hidden_states)
            visual_loss = self.visual_loss_fct(
                projected, visual_target_features.detach()
            )

        return text_loss, visual_loss

    def _compute_text_loss(self, latent_hidden_states, text_explain_labels):
        if self.auxiliary_text_decoder is not None:
            decoder_embedding = self.auxiliary_text_decoder.get_input_embeddings()
        else:
            decoder_embedding = self.get_input_embeddings()

        batch_size = latent_hidden_states.shape[0]
        num_steps = latent_hidden_states.shape[1]
        loss_total = 0.0
        effective_steps = 0

        for step_idx in range(num_steps):
            latent_embd = latent_hidden_states[:, step_idx : step_idx + 1, :]
            step_labels = text_explain_labels[:, step_idx, :]

            safe_ids = step_labels.clone()
            safe_ids[safe_ids == -100] = 0
            explain_embeds = decoder_embedding(safe_ids)

            projected_latent = self.decoder_pj_in(latent_embd)
            decoder_input_embeds = torch.cat([projected_latent, explain_embeds], dim=1)

            prefix_labels = torch.full(
                (batch_size, 1), -100,
                dtype=step_labels.dtype, device=step_labels.device,
            )
            full_labels = torch.cat([prefix_labels, step_labels], dim=1)

            if (full_labels != -100).sum() == 0:
                continue

            explain_mask = (step_labels != -100).long()
            latent_mask = torch.ones(
                (batch_size, 1), dtype=torch.long, device=step_labels.device
            )
            full_attention_mask = torch.cat([latent_mask, explain_mask], dim=1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if self.auxiliary_text_decoder is not None:
                    dec_out = self.auxiliary_text_decoder(
                        inputs_embeds=decoder_input_embeds,
                        attention_mask=full_attention_mask,
                        output_hidden_states=True,
                    )
                    logits = dec_out.logits
                else:
                    dec_out = self.model.language_model(
                        input_ids=None,
                        inputs_embeds=decoder_input_embeds,
                        attention_mask=full_attention_mask,
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    logits = self.lm_head(dec_out.hidden_states[-1])

            if not isinstance(self.decoder_pj_out, nn.Identity):
                logits = self.decoder_pj_out(logits)

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = full_labels[..., 1:].contiguous()
            loss = self.text_loss_fct(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
            )
            loss_total += loss
            effective_steps += 1

        if effective_steps > 0:
            loss_total /= effective_steps
        return loss_total
