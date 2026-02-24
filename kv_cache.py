"""
kv_cache.py
-----------
PagedAttention: the core vLLM innovation.

The problem with naive KV caching:
  Pre-allocate max_seq_len * max_batch_size memory upfront.
  With 2048 tokens and 32 batch → 98% of that memory is often wasted
  because sequences finish at different lengths.

vLLM's solution — treat KV cache like virtual memory:
  Divide the KV cache into fixed-size BLOCKS (e.g. 16 tokens each).
  Each sequence holds a list of block IDs, allocated on demand.
  When a sequence finishes, its blocks are returned to the free pool.
  Different sequences can share blocks (for prefix caching — not shown here).

Block table:
  sequence_id → [block_id_0, block_id_1, ...]
  block 0 holds tokens 0-15, block 1 holds tokens 16-31, etc.

Physical layout of the cache tensor:
  [num_blocks, 2, block_size, n_kv_head, head_dim]
   ^           ^              ^
   block idx   K or V         per block
"""

from typing import Dict, List, Optional
import torch

from config import CacheConfig, ModelConfig


class KVCacheBlock:
    """One page in the KV cache."""
    __slots__ = ("block_id", "ref_count", "num_filled")

    def __init__(self, block_id: int):
        self.block_id   = block_id
        self.ref_count  = 0
        self.num_filled = 0   # how many token slots are used


class BlockAllocator:
    """
    Manages the pool of KV cache blocks.
    Tracks which blocks are free and allocates / frees them per sequence.
    """
    def __init__(self, cache_cfg: CacheConfig):
        self.block_size = cache_cfg.block_size
        self.blocks: List[KVCacheBlock] = [
            KVCacheBlock(i) for i in range(cache_cfg.num_blocks)
        ]
        self.free_block_ids: List[int] = list(range(cache_cfg.num_blocks))

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def can_allocate(self, num_blocks: int) -> bool:
        return self.num_free_blocks >= num_blocks

    def allocate(self) -> KVCacheBlock:
        """Allocate one block. Raises if pool is exhausted."""
        if not self.free_block_ids:
            raise RuntimeError("KV cache out of memory — no free blocks")
        block_id = self.free_block_ids.pop()
        block = self.blocks[block_id]
        block.ref_count  = 1
        block.num_filled = 0
        return block

    def free(self, block: KVCacheBlock):
        """Return a block to the free pool."""
        block.ref_count -= 1
        if block.ref_count == 0:
            block.num_filled = 0
            self.free_block_ids.append(block.block_id)


class KVCache:
    """
    Physical KV cache storage as a single pre-allocated tensor.

    Shape: [num_blocks, 2, block_size, n_kv_head, head_dim]
           [pages,      K/V, tokens,   heads,      dim    ]

    Sequences read/write via their block table (list of block IDs).
    """
    def __init__(self, cache_cfg: CacheConfig, model_cfg: ModelConfig,
                 device: torch.device):
        head_dim = model_cfg.hidden // model_cfg.n_head
        # Pre-allocate all memory upfront — no fragmentation
        self.data = torch.zeros(
            cache_cfg.num_blocks, 2, cache_cfg.block_size,
            model_cfg.n_kv_head, head_dim,
            dtype=torch.float16, device=device,
        )
        self.block_size = cache_cfg.block_size

    def write(self, block_id: int, slot: int, k: torch.Tensor, v: torch.Tensor):
        """Write one token's K and V into a specific block slot."""
        self.data[block_id, 0, slot] = k   # key
        self.data[block_id, 1, slot] = v   # value

    def gather(self, block_ids: List[int], num_tokens: int) -> tuple:
        """
        Gather all K and V tensors for a sequence given its block table.
        Returns (K, V) each of shape [num_tokens, n_kv_head, head_dim].
        """
        blocks_needed = (num_tokens + self.block_size - 1) // self.block_size
        k_list, v_list = [], []
        tokens_left = num_tokens

        for i in range(blocks_needed):
            block_id   = block_ids[i]
            tokens_this = min(self.block_size, tokens_left)
            k_list.append(self.data[block_id, 0, :tokens_this])
            v_list.append(self.data[block_id, 1, :tokens_this])
            tokens_left -= tokens_this

        return torch.cat(k_list, dim=0), torch.cat(v_list, dim=0)
