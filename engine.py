"""
engine.py
---------
The inference engine: orchestrates the full generate loop.

Each step:
  1. Scheduler decides which sequences to prefill and which to decode
  2. Build the token tensor (prefill = full prompt, decode = last token only)
  3. Run the model forward pass
  4. Sample the next token for each sequence
  5. Update scheduler state (append tokens, free finished blocks, promote waiting)
  6. Return any newly finished sequences

Prefill and decode are batched separately because they have different
compute characteristics — prefill is compute-bound, decode is memory-bound.
In production vLLM they're sometimes chunked and interleaved.
"""

import torch
from typing import List, Dict, Optional

from config         import ModelConfig, CacheConfig, ServingConfig, SamplingParams
from process_groups import ProcessGroups
from kv_cache       import KVCache
from model          import NanoVLLMModel
from scheduler      import Scheduler, Sequence
from sampling       import sample


class InferenceEngine:
    def __init__(
        self,
        model_cfg:   ModelConfig,
        cache_cfg:   CacheConfig,
        serving_cfg: ServingConfig,
        pg:          ProcessGroups,
        device:      torch.device,
    ):
        self.pg     = pg
        self.device = device

        self.model = NanoVLLMModel(model_cfg, pg).to(device).half()
        self.kv_cache  = KVCache(cache_cfg, model_cfg, device)
        self.scheduler = Scheduler(cache_cfg, serving_cfg)

        # Completed results keyed by seq_id
        self.results: Dict[int, List[int]] = {}

    def add_request(self, prompt_ids: List[int], params: SamplingParams) -> int:
        return self.scheduler.add_request(prompt_ids, params)

    def step(self) -> List[Sequence]:
        """
        Run one decode step. Returns any sequences that finished this step.
        """
        prefill_seqs, decode_seqs = self.scheduler.schedule()
        all_seqs = prefill_seqs + decode_seqs

        if not all_seqs:
            return []

        # ── Build input token tensor ──────────────────────────────────────
        # Prefill: send the full prompt
        # Decode:  send only the last token (KV cache holds the rest)
        token_list = []
        seq_lens   = []
        is_prefill = len(prefill_seqs) > 0 and len(decode_seqs) == 0

        if is_prefill:
            for seq in prefill_seqs:
                token_list.extend(seq.all_token_ids)
                seq_lens.append(seq.total_len)
        else:
            for seq in decode_seqs:
                token_list.append(seq.all_token_ids[-1])
                seq_lens.append(seq.total_len)

        tokens   = torch.tensor(token_list, dtype=torch.long, device=self.device)
        block_ids = [[b.block_id for b in seq.block_table] for seq in all_seqs]

        # ── Forward pass ─────────────────────────────────────────────────
        logits = self.model(tokens, self.kv_cache, block_ids, seq_lens, is_prefill)

        # ── Sample next tokens (driver rank only) ────────────────────────
        new_tokens = sample(logits, [s.sampling_params for s in all_seqs])

        # ── Update scheduler ─────────────────────────────────────────────
        finished = self.scheduler.update(all_seqs, new_tokens)

        # Store results for finished sequences
        for seq in finished:
            self.results[seq.seq_id] = seq.output_ids

        return finished

    def generate(self, prompt_ids: List[int], params: SamplingParams) -> List[int]:
        """
        Blocking single-request generation. Returns output token ids.
        Useful for testing; production uses add_request() + step() loop.
        """
        seq_id = self.add_request(prompt_ids, params)
        while seq_id not in self.results:
            self.step()
        return self.results[seq_id]

    @property
    def has_work(self) -> bool:
        return self.scheduler.has_work
