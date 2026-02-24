"""
attention.py
------------
Paged attention: attention that reads/writes the KV cache block-by-block.

Two modes per forward call:
  PREFILL  — process the entire prompt at once (all tokens attend to each other)
             Writes all prompt KV pairs into the cache.
  DECODE   — process one new token at a time
             Writes the new token's KV, then attends over the full cached history.

This is why vLLM separates prefill and decode into different phases:
  Prefill  = compute-bound  (large matrix multiply over prompt tokens)
  Decode   = memory-bound   (one token, reading KV cache for whole history)
"""

import math
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from typing import List, Optional

from config        import ModelConfig
from kv_cache      import KVCache
from process_groups import ProcessGroups


class PagedAttention(nn.Module):
    """
    Multi-head attention (with optional GQA) backed by a paged KV cache.
    Tensor-parallel: each rank owns (n_head / tp_size) query heads.
    KV heads may be fewer (GQA) but are also sharded across TP ranks.
    """
    def __init__(self, model_cfg: ModelConfig, pg: ProcessGroups):
        super().__init__()
        assert model_cfg.n_head     % pg.tp_size == 0
        assert model_cfg.n_kv_head  % pg.tp_size == 0

        self.pg           = pg
        self.n_head_local = model_cfg.n_head    // pg.tp_size
        self.n_kv_local   = model_cfg.n_kv_head // pg.tp_size
        self.head_dim     = model_cfg.hidden     // model_cfg.n_head
        self.hidden       = model_cfg.hidden
        self.hidden_local = self.n_head_local * self.head_dim

        # Each rank holds its own Q/K/V/O weight shard
        self.q_proj = nn.Linear(model_cfg.hidden, self.hidden_local,      bias=False)
        self.k_proj = nn.Linear(model_cfg.hidden, self.n_kv_local * self.head_dim, bias=False)
        self.v_proj = nn.Linear(model_cfg.hidden, self.n_kv_local * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.hidden_local, model_cfg.hidden,      bias=False)

    def forward(
        self,
        x:          torch.Tensor,        # [num_tokens, hidden]
        kv_cache:   KVCache,
        block_ids:  List[List[int]],     # per-sequence block table
        seq_lens:   List[int],           # current length of each sequence
        is_prefill: bool,
    ) -> torch.Tensor:

        q = self.q_proj(x).view(-1, self.n_head_local, self.head_dim)
        k = self.k_proj(x).view(-1, self.n_kv_local,   self.head_dim)
        v = self.v_proj(x).view(-1, self.n_kv_local,   self.head_dim)

        # Write new K/V into the cache
        token_offset = 0
        for seq_idx, seq_len in enumerate(seq_lens):
            for t in range(seq_len if is_prefill else 1):
                tok_pos   = (0 if is_prefill else seq_len - 1) + (t if is_prefill else 0)
                block_idx = tok_pos // kv_cache.block_size
                slot      = tok_pos %  kv_cache.block_size
                block_id  = block_ids[seq_idx][block_idx]
                kv_cache.write(block_id, slot,
                               k[token_offset + t], v[token_offset + t])
            token_offset += seq_len if is_prefill else 1

        # Compute attention using cached K/V
        out_parts = []
        token_offset = 0
        for seq_idx, seq_len in enumerate(seq_lens):
            num_q_tokens = seq_len if is_prefill else 1
            q_seq = q[token_offset: token_offset + num_q_tokens]  # [T_q, H, D]

            # Gather full K/V history from paged cache
            k_full, v_full = kv_cache.gather(block_ids[seq_idx], seq_len)

            # GQA: expand KV heads to match Q heads if needed
            if self.n_kv_local < self.n_head_local:
                repeat = self.n_head_local // self.n_kv_local
                k_full = k_full.repeat_interleave(repeat, dim=1)
                v_full = v_full.repeat_interleave(repeat, dim=1)

            # Standard scaled dot-product attention
            # q_seq: [T_q, H, D] → [H, T_q, D]
            q_t = q_seq.transpose(0, 1)
            k_t = k_full.transpose(0, 1)   # [H, T_kv, D]
            v_t = v_full.transpose(0, 1)

            scores = torch.matmul(q_t, k_t.transpose(-2, -1)) / math.sqrt(self.head_dim)

            # Causal mask for prefill only (decode attends to all cached tokens)
            if is_prefill:
                mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
                scores.masked_fill_(mask.unsqueeze(0), float("-inf"))

            attn = F.softmax(scores, dim=-1)
            ctx  = torch.matmul(attn, v_t)           # [H, T_q, D]
            ctx  = ctx.transpose(0, 1).contiguous()  # [T_q, H, D]
            ctx  = ctx.view(num_q_tokens, self.hidden_local)

            out_parts.append(ctx)
            token_offset += num_q_tokens

        out = torch.cat(out_parts, dim=0)    # [total_tokens, hidden_local]
        out = self.o_proj(out)               # [total_tokens, hidden]

        # AllReduce across TP ranks (same as training)
        dist.all_reduce(out, group=self.pg.tp_group)
        return out
