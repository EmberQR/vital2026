import torch
from typing import List


def constrained_first_token(logits: torch.Tensor, candidate_ids: List[int]) -> int:
    candidate_logits = [(tid, logits[tid].item()) for tid in candidate_ids]
    return max(candidate_logits, key=lambda x: x[1])[0]


def decode_yes_no(logits: torch.Tensor, tokenizer) -> str:
    candidates = set()
    for text in ["Yes", "No", "yes", "no"]:
        candidates.update(tokenizer.encode(text, add_special_tokens=False))
    best_id = constrained_first_token(logits, list(candidates))
    return tokenizer.decode([best_id], skip_special_tokens=True).strip()


def decode_single_choice(logits: torch.Tensor, tokenizer) -> str:
    candidates = set()
    for letter in ["A", "B", "C", "D"]:
        candidates.update(tokenizer.encode(letter, add_special_tokens=False))
    best_id = constrained_first_token(logits, list(candidates))
    return tokenizer.decode([best_id], skip_special_tokens=True).strip()


def decode_multi_choice(logits: torch.Tensor, tokenizer, gap_threshold: float = 2.0) -> str:
    letter_scores = {}
    for letter in ["A", "B", "C", "D"]:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        best_id = max(ids, key=lambda tid: logits[tid].item())
        letter_scores[letter] = logits[best_id].item()

    sorted_letters = sorted(letter_scores.items(), key=lambda x: x[1], reverse=True)
    selected = [sorted_letters[0][0]]
    for i in range(1, len(sorted_letters)):
        gap = sorted_letters[i - 1][1] - sorted_letters[i][1]
        if gap < gap_threshold:
            selected.append(sorted_letters[i][0])
        else:
            break
    return ", ".join(sorted(selected))
