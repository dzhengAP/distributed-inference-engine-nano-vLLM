"""
process_groups.py
-----------------
Inference only needs Tensor Parallelism (TP).
No pipeline parallelism — latency matters more than throughput here.
No data parallelism — we're running one model, not N replicas.

TP splits attention heads and FFN weights across GPUs.
One AllReduce per layer in the forward pass (same as training TP).
"""

import torch.distributed as dist


class ProcessGroups:
    def __init__(self, tp_size: int):
        assert dist.is_initialized()
        world = dist.get_world_size()
        assert world == tp_size, \
            f"For inference, world_size ({world}) should equal tp_size ({tp_size})"

        self.tp_size = tp_size
        rank = dist.get_rank()

        # One TP group containing all ranks
        ranks = list(range(tp_size))
        self.tp_group = dist.new_group(ranks)
        self.tp_rank  = rank

    @property
    def rank(self):
        return dist.get_rank()

    @property
    def is_driver(self):
        """Rank 0 drives scheduling and returns results to the caller."""
        return self.tp_rank == 0
