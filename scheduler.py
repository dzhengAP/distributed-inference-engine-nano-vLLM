"""
scheduler.py
------------
Continuous batching: vLLM's second core innovation after PagedAttention.

The problem with naive batching:
  Batch all requests, wait for the LONGEST sequence to finish.
  Short sequences sit idle while long ones keep generating.
  GPU utilization tanks.

vLLM's solution — treat generation like a streaming pipeline:
  Every decode step, check if any sequence just finished.
  If so, immediately swap in a waiting request and start its prefill.
  The GPU is always busy with active sequences.

Sequence lifecycle:
  WAITING  → not yet started, sitting in queue
  PREFILL  → prompt being processed this step (one-shot)
  RUNNING  → actively decoding, one token per step
  FINISHED → hit EOS or max_new_tokens
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Dict
import torch

from config        import CacheConfig, SamplingParams
from kv_cache      import BlockAllocator, KVCacheBlock


class SeqStatus(Enum):
    WAITING  = auto()
    PREFILL  = auto()
    RUNNING  = auto()
    FINISHED = auto()


@dataclass
class Sequence:
    seq_id:          int
    prompt_ids:      List[int]
    sampling_params: SamplingParams

    status:          SeqStatus   = SeqStatus.WAITING
    output_ids:      List[int]   = field(default_factory=list)
    block_table:     List[KVCacheBlock] = field(default_factory=list)

    @property
    def all_token_ids(self) -> List[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def is_done(self) -> bool:
        return self.status == SeqStatus.FINISHED


class Scheduler:
    """
    Decides which sequences run each step and manages block allocation.

    Each step produces two lists:
      prefill_seqs — sequences whose prompt hasn't been processed yet
      running_seqs — sequences currently decoding (one token per step)

    After the model runs, call update() to:
      - append the new token to each sequence
      - move newly-arrived sequences from prefill → running
      - finish sequences that hit EOS or max length
      - free blocks from finished sequences
      - promote waiting sequences into the batch
    """
    def __init__(self, cache_cfg: CacheConfig, serving_cfg, eos_token_id: int = 2):
        self.allocator      = BlockAllocator(cache_cfg)
        self.max_batch_size = serving_cfg.max_batch_size
        self.eos_token_id   = eos_token_id
        self.block_size     = cache_cfg.block_size

        self.waiting:  List[Sequence] = []
        self.running:  List[Sequence] = []
        self._seq_counter = 0

    def add_request(self, prompt_ids: List[int], sampling_params: SamplingParams) -> int:
        seq_id = self._seq_counter
        self._seq_counter += 1
        self.waiting.append(Sequence(seq_id, prompt_ids, sampling_params))
        return seq_id

    def _blocks_needed(self, seq: Sequence, extra_tokens: int = 0) -> int:
        total = seq.total_len + extra_tokens
        return (total + self.block_size - 1) // self.block_size

    def _ensure_blocks(self, seq: Sequence):
        """Allocate any new blocks the sequence needs for its current length."""
        needed = self._blocks_needed(seq)
        while len(seq.block_table) < needed:
            seq.block_table.append(self.allocator.allocate())

    def schedule(self):
        """
        Returns (prefill_seqs, running_seqs) for the current step.
        Promotes waiting requests into the batch when there's capacity.
        """
        # Promote waiting → running if we have room
        while self.waiting and len(self.running) < self.max_batch_size:
            seq = self.waiting[0]
            blocks_needed = self._blocks_needed(seq, extra_tokens=1)
            if not self.allocator.can_allocate(blocks_needed):
                break   # OOM — wait for running sequences to free blocks
            self.waiting.pop(0)
            seq.status = SeqStatus.PREFILL
            self._ensure_blocks(seq)
            self.running.append(seq)

        prefill_seqs = [s for s in self.running if s.status == SeqStatus.PREFILL]
        decode_seqs  = [s for s in self.running if s.status == SeqStatus.RUNNING]
        return prefill_seqs, decode_seqs

    def update(self, seqs: List[Sequence], new_token_ids: List[int]):
        """
        Append new tokens, transition states, free finished sequences.
        Called after each model forward pass.
        """
        finished = []
        for seq, token_id in zip(seqs, new_token_ids):
            seq.output_ids.append(token_id)

            # Allocate new block if we crossed a block boundary
            self._ensure_blocks(seq)

            # Transition prefill → running
            if seq.status == SeqStatus.PREFILL:
                seq.status = SeqStatus.RUNNING

            # Check termination
            done = (
                token_id == self.eos_token_id or
                len(seq.output_ids) >= seq.sampling_params.max_new_tokens
            )
            if done:
                seq.status = SeqStatus.FINISHED
                finished.append(seq)

        # Free blocks and remove from running
        for seq in finished:
            for block in seq.block_table:
                self.allocator.free(block)
            self.running.remove(seq)

        return finished

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)
