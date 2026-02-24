"""
model.py
--------
Tensor-parallel transformer for inference.

Differences from a training model:
  - No dropout, no backward, runs in torch.no_grad()
  - forward() takes a batch of sequences in two modes:
      prefill  → process full prompts, populate KV cache
      decode   → process one new token per sequence, read KV cache
  - Weights loaded in float16 (inference precision)
  - FFN uses SwiGLU (same as LLaMA) — gate * silu(up) * down
"""

import torch
import torch.nn as nn
import torch.distributed as dist

from config         import ModelConfig
from process_groups import ProcessGroups
from kv_cache       import KVCache
from attention      import PagedAttention
from typing         import List


class SwiGLU(nn.Module):
    """
    SwiGLU FFN: two parallel projections, one gated.
    Up-proj and gate-proj are column-parallel (no comm).
    Down-proj is row-parallel (AllReduce).
    """
    def __init__(self, hidden: int, ffn_hidden: int, pg: ProcessGroups):
        super().__init__()
        assert ffn_hidden % pg.tp_size == 0
        self.ffn_local = ffn_hidden // pg.tp_size
        self.pg        = pg

        self.gate = nn.Linear(hidden, self.ffn_local, bias=False)
        self.up   = nn.Linear(hidden, self.ffn_local, bias=False)
        self.down = nn.Linear(self.ffn_local, hidden, bias=False)
        self.act  = nn.SiLU()

    def forward(self, x):
        out = self.down(self.act(self.gate(x)) * self.up(x))
        dist.all_reduce(out, group=self.pg.tp_group)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, model_cfg: ModelConfig, pg: ProcessGroups):
        super().__init__()
        self.ln1  = nn.RMSNorm(model_cfg.hidden)
        self.attn = PagedAttention(model_cfg, pg)
        self.ln2  = nn.RMSNorm(model_cfg.hidden)
        self.ffn  = SwiGLU(model_cfg.hidden, model_cfg.ffn_hidden, pg)

    def forward(self, x, kv_cache, block_ids, seq_lens, is_prefill):
        x = x + self.attn(self.ln1(x), kv_cache, block_ids, seq_lens, is_prefill)
        x = x + self.ffn(self.ln2(x))
        return x


class NanoVLLMModel(nn.Module):
    """
    The full transformer. Holds the embedding, all blocks, and the LM head.
    Each rank holds weight shards for all layers (TP splits within each layer).
    """
    def __init__(self, model_cfg: ModelConfig, pg: ProcessGroups):
        super().__init__()
        self.model_cfg = model_cfg
        self.embed  = nn.Embedding(model_cfg.vocab_size, model_cfg.hidden)
        self.blocks = nn.ModuleList([
            TransformerBlock(model_cfg, pg) for _ in range(model_cfg.n_layer)
        ])
        self.ln_f   = nn.RMSNorm(model_cfg.hidden)
        self.lm_head = nn.Linear(model_cfg.hidden, model_cfg.vocab_size, bias=False)

    @torch.no_grad()
    def forward(
        self,
        token_ids:  torch.Tensor,    # [total_tokens] — all seqs concatenated
        kv_cache:   KVCache,
        block_ids:  List[List[int]], # per-sequence block tables
        seq_lens:   List[int],       # current length of each sequence
        is_prefill: bool,
    ) -> torch.Tensor:
        """
        Returns logits for the LAST token of each sequence.
        Shape: [num_sequences, vocab_size]
        """
        x = self.embed(token_ids)   # [total_tokens, hidden]

        for block in self.blocks:
            x = block(x, kv_cache, block_ids, seq_lens, is_prefill)

        x = self.ln_f(x)

        # Extract only the last token of each sequence for next-token prediction
        last_token_indices = []
        offset = 0
        for seq_len in seq_lens:
            last_token_indices.append(offset + seq_len - 1)
            offset += seq_len

        last_hidden = x[last_token_indices]              # [num_seqs, hidden]
        return self.lm_head(last_hidden)                  # [num_seqs, vocab_size]
