import torch
from typing import List


def decode_latent_to_text(
    model,
    latent_hidden_states: torch.Tensor,
    tokenizer,
    max_new_tokens: int = 128,
) -> List[str]:
    """
    Decode latent hidden states into text via the auxiliary text decoder.

    The decoder takes projected latent embeddings as prefix and
    autoregressively generates the implicit reasoning text.

    Args:
        model: VITALGenerator with loaded auxiliary_text_decoder and decoder_pj_in.
        latent_hidden_states: [1, K, hidden_size] from the latent reasoning loop.
        tokenizer: Tokenizer (shared vocab between main model and decoder).
        max_new_tokens: Maximum tokens to generate per latent step.

    Returns:
        List of decoded text strings, one per latent step.
    """
    if model.auxiliary_text_decoder is None:
        return ["(text decoder not loaded)"] * latent_hidden_states.shape[1]

    decoder = model.auxiliary_text_decoder
    pj_in = model.decoder_pj_in
    decoder_device = next(decoder.parameters()).device
    decoder_embedding = decoder.get_input_embeddings()

    eos_ids = {tokenizer.eos_token_id}
    if hasattr(tokenizer, "added_tokens_encoder"):
        for tok_str, tok_id in tokenizer.added_tokens_encoder.items():
            if "end" in tok_str.lower():
                eos_ids.add(tok_id)

    n_steps = latent_hidden_states.shape[1]
    texts = []

    for step_idx in range(n_steps):
        latent_embd = latent_hidden_states[:, step_idx : step_idx + 1, :]

        with torch.no_grad():
            projected = pj_in(
                latent_embd.to(device=pj_in.weight.device, dtype=pj_in.weight.dtype)
            )
        projected = projected.to(device=decoder_device, dtype=torch.bfloat16)

        generated_tokens = []
        next_input = projected
        kv_cache = None

        for _ in range(max_new_tokens):
            with torch.no_grad():
                dec_out = decoder(
                    inputs_embeds=next_input,
                    past_key_values=kv_cache,
                    use_cache=True,
                    return_dict=True,
                )

            kv_cache = dec_out.past_key_values
            logits = dec_out.logits[:, -1, :]
            next_token = logits.argmax(dim=-1)

            if next_token.item() in eos_ids:
                break

            generated_tokens.append(next_token.item())
            next_input = decoder_embedding(
                next_token.unsqueeze(0).to(decoder_device)
            )

        text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        texts.append(text)

    return texts
