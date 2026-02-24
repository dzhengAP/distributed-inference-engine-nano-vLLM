from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    vocab_size:  int = 32000
    hidden:      int = 512
    n_head:      int = 8
    n_kv_head:   int = 8      # < n_head enables Grouped Query Attention (GQA)
    n_layer:     int = 8
    ffn_hidden:  int = 1536   # typically 4x or 2.67x hidden (SwiGLU)
    max_seq_len: int = 2048


@dataclass
class CacheConfig:
    block_size:   int = 16    # tokens per KV cache block (vLLM default: 16)
    num_blocks:   int = 256   # total blocks in the pool
    # Each block holds [2, block_size, n_kv_head, head_dim] (key + value)


@dataclass
class ParallelConfig:
    tp_size: int = 1          # tensor parallel degree


@dataclass
class SamplingParams:
    temperature:  float = 1.0
    top_p:        float = 1.0
    top_k:        int   = -1  # -1 = disabled
    max_new_tokens: int = 128


@dataclass
class ServingConfig:
    max_batch_size:    int = 8
    max_waiting:       int = 32   # max requests in the waiting queue
