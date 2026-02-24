"""
serve.py — nano-vLLM entrypoint
--------------------------------
Demonstrates continuous batching with the inference engine.

Run (single GPU):
  python serve.py

Run (tensor parallel across 2 GPUs):
  torchrun --nproc_per_node=2 serve.py --tp 2
"""

import os, time, argparse
import torch
import torch.distributed as dist

from config  import ModelConfig, CacheConfig, ServingConfig, SamplingParams
from process_groups import ProcessGroups
from engine  import InferenceEngine


# ── Toy tokenizer (replace with real BPE tokenizer in practice) ──────────────

VOCAB = list("abcdefghijklmnopqrstuvwxyz .,!?\n") + ["<eos>"]
STOI  = {c: i for i, c in enumerate(VOCAB)}
ITOS  = {i: c for c, i in STOI.items()}
EOS_ID = STOI["<eos>"]

def encode(text: str):
    return [STOI.get(c, 0) for c in text.lower()]

def decode(ids):
    return "".join(ITOS.get(i, "?") for i in ids)


# ── Demo ──────────────────────────────────────────────────────────────────────

def run_demo(engine: InferenceEngine, rank: int):
    prompts = [
        "hello world",
        "the quick brown fox",
        "distributed inference",
        "paged attention is",
    ]
    sampling = SamplingParams(temperature=0.8, top_p=0.9, max_new_tokens=20)

    if rank == 0:
        print("\n── Submitting requests ───────────────────────────────")
        for i, prompt in enumerate(prompts):
            seq_id = engine.add_request(encode(prompt), sampling)
            print(f"  [{seq_id}] prompt: '{prompt}'")

        print("\n── Continuous batching loop ──────────────────────────")

    t0    = time.time()
    steps = 0

    while engine.has_work:
        finished = engine.step()
        steps   += 1

        if rank == 0:
            for seq in finished:
                output = decode(engine.results[seq.seq_id])
                prompt = prompts[seq.seq_id]
                print(f"  [{seq.seq_id}] '{prompt}' → '{output}'  "
                      f"(finished at step {steps})")

    if rank == 0:
        elapsed = time.time() - t0
        print(f"\n── Done | {steps} steps | {elapsed*1000:.1f}ms total ────")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp",  type=int, default=1)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    use_cpu = args.cpu or not torch.cuda.is_available()
    backend = "gloo" if use_cpu else "nccl"
    device  = torch.device("cpu" if use_cpu else
                           f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}")

    if args.tp > 1:
        dist.init_process_group(backend=backend)
        if not use_cpu:
            torch.cuda.set_device(device)
        pg = ProcessGroups(tp_size=args.tp)
    else:
        # Single process — create a dummy process group
        dist.init_process_group(backend="gloo",
                                init_method="tcp://localhost:12355",
                                rank=0, world_size=1)
        pg = ProcessGroups(tp_size=1)

    rank = dist.get_rank()

    # Small config so it runs without real weights
    model_cfg   = ModelConfig(vocab_size=len(VOCAB), hidden=128, n_head=4,
                               n_kv_head=4, n_layer=4, ffn_hidden=256, max_seq_len=128)
    cache_cfg   = CacheConfig(block_size=8, num_blocks=128)
    serving_cfg = ServingConfig(max_batch_size=4, max_waiting=16)

    engine = InferenceEngine(model_cfg, cache_cfg, serving_cfg, pg, device)

    run_demo(engine, rank)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
