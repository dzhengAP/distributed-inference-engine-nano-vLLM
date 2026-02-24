"""
sampling.py
-----------
Token sampling from logits.

Three strategies (applied in order):
  1. Temperature — flatten or sharpen the distribution
  2. Top-k       — keep only the k highest-probability tokens
  3. Top-p       — keep the smallest set of tokens summing to probability p
  4. Sample      — multinomial draw (or argmax if temperature == 0)
"""

import torch
import torch.nn.functional as F
from typing import List

from config import SamplingParams


def sample(logits: torch.Tensor, params: List[SamplingParams]) -> List[int]:
    """
    logits: [num_seqs, vocab_size]
    params: one SamplingParams per sequence
    Returns: list of sampled token ids, one per sequence
    """
    token_ids = []

    for i, p in enumerate(params):
        logit = logits[i]   # [vocab_size]

        # ── Greedy (temperature = 0) ──────────────────────────────────────
        if p.temperature == 0.0:
            token_ids.append(logit.argmax().item())
            continue

        # ── Temperature scaling ───────────────────────────────────────────
        logit = logit / p.temperature

        # ── Top-k filtering ───────────────────────────────────────────────
        if p.top_k > 0:
            topk_vals = torch.topk(logit, min(p.top_k, logit.size(-1))).values
            logit = logit.masked_fill(logit < topk_vals[-1], float("-inf"))

        # ── Top-p (nucleus) filtering ────────────────────────────────────
        if p.top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logit, descending=True)
            cumprobs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            # Remove tokens after cumulative prob exceeds top_p
            remove = cumprobs - F.softmax(sorted_logits, dim=-1) > p.top_p
            sorted_logits[remove] = float("-inf")
            logit = torch.zeros_like(logit).scatter_(0, sorted_idx, sorted_logits)

        # ── Sample ───────────────────────────────────────────────────────
        probs = F.softmax(logit, dim=-1)
        token_ids.append(torch.multinomial(probs, num_samples=1).item())

    return token_ids
