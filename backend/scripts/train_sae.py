"""Train a custom JumpReLU SAE on any layer of Gemma-2-2B (Mac M4 Pro MPS or GCP CUDA).

Examples (run from backend/):
  # 1-2 minute smoke test on your Mac to verify everything works
  uv run python scripts/train_sae.py --preset smoke

  # Overnight run on M4 Pro (50M tokens, layer 12, 16k width)
  uv run python scripts/train_sae.py --preset overnight --layer 12

  # GCP Spot GPU run (500M tokens; pass --tokens 4000000000 for full Gemma Scope scale)
  uv run python scripts/train_sae.py --preset gcp --layer 12 --wandb

  # Resume after a Spot VM preemption
  uv run python scripts/train_sae.py --preset gcp --layer 12 --resume data/checkpoints/<run>/...
"""

from __future__ import annotations

import os

# Xet downloads fail on some networks; force plain HTTP before importing HF libs.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sae_lens import (
    BatchTopKTrainingSAEConfig,
    JumpReLUTrainingSAEConfig,
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
)

from app.model import MODELS, default_device, resid_hook

D_MODEL = 2304

PRESETS = {
    "smoke": dict(
        dataset="NeelNanda/pile-10k",
        tokens=100_000,
        d_sae=4096,
        context_size=128,
        store_batch=8,
        train_batch=1024,
        n_batches_in_buffer=8,
        n_checkpoints=0,
    ),
    "overnight": dict(
        dataset="HuggingFaceFW/fineweb-edu",
        tokens=50_000_000,
        d_sae=16384,
        context_size=256,
        store_batch=16,
        train_batch=2048,
        n_batches_in_buffer=32,
        n_checkpoints=5,
    ),
    "gcp": dict(
        dataset="HuggingFaceFW/fineweb-edu",
        tokens=500_000_000,
        d_sae=16384,
        context_size=512,
        store_batch=32,
        train_batch=4096,
        n_batches_in_buffer=64,
        n_checkpoints=10,
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a JumpReLU SAE on Gemma-2-2B.")
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--arch", choices=["batchtopk", "jumprelu"], default="batchtopk", help="SAE architecture (batchtopk enforces exact L0=k)")
    ap.add_argument("--k", type=int, default=100, help="Target L0 active features (batchtopk)")
    ap.add_argument("--model", choices=list(MODELS), default="base")
    ap.add_argument("--layer", type=int, default=12, help="Gemma-2-2B layer (0..25)")
    ap.add_argument("--dataset", default=None, help="HuggingFace text dataset path")
    ap.add_argument("--tokens", type=int, default=None, help="Total training tokens")
    ap.add_argument("--d-sae", type=int, default=None, help="SAE width (e.g. 4096, 16384, 65536)")
    ap.add_argument("--l0-coeff", type=float, default=1.0, help="Sparsity penalty weight (higher = sparser)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None, help="mps | cuda | cpu (auto-detected if omitted)")
    ap.add_argument("--dtype", default=None, help="bfloat16 | float32 (default: bfloat16 on cuda, float32 on mps/cpu)")
    ap.add_argument("--out", default="data/checkpoints", help="Checkpoint directory")
    ap.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    ap.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    args = ap.parse_args()

    if not 0 <= args.layer <= 25:
        raise SystemExit("--layer must be in 0..25")

    p = PRESETS[args.preset]
    device = args.device or default_device()
    # CUDA runs bf16 natively & fast; MPS fp32 avoids Gemma-2 bf16 numerical quirks (override with --dtype bfloat16 for speed).
    dtype = args.dtype or ("bfloat16" if device == "cuda" else "float32")
    tokens = args.tokens or p["tokens"]
    d_sae = args.d_sae or p["d_sae"]
    dataset = args.dataset or p["dataset"]
    train_batch = p["train_batch"]
    total_steps = max(1, tokens // train_batch)

    if args.arch == "batchtopk":
        sae_cfg = BatchTopKTrainingSAEConfig(
            d_in=D_MODEL,
            d_sae=d_sae,
            k=args.k,
            dtype=dtype,
            device=device,
            normalize_activations="expected_average_only_in",
        )
    else:
        sae_cfg = JumpReLUTrainingSAEConfig(
            d_in=D_MODEL,
            d_sae=d_sae,
            dtype=dtype,
            device=device,
            normalize_activations="expected_average_only_in",
            l0_coefficient=args.l0_coeff,
            l0_warm_up_steps=max(1, total_steps // 20),
            jumprelu_init_threshold=0.1,
            jumprelu_bandwidth=0.05,
        )

    cfg = LanguageModelSAERunnerConfig(
        sae=sae_cfg,
        model_name=MODELS[args.model],
        hook_name=resid_hook(args.layer),
        dataset_path=dataset,
        is_dataset_tokenized=False,
        streaming=True,
        context_size=p["context_size"],
        training_tokens=tokens,
        store_batch_size_prompts=p["store_batch"],
        train_batch_size_tokens=train_batch,
        n_sequences_in_buffer=p["n_batches_in_buffer"],
        lr=args.lr,
        lr_scheduler_name="cosineannealing",
        lr_warm_up_steps=max(1, total_steps // 20),
        lr_decay_steps=max(1, total_steps // 5),
        device=device,
        dtype=dtype,
        act_store_device="cpu",
        exclude_special_tokens=True,  # skip <bos> huge-norm outlier
        n_batches_for_norm_estimate=100,
        n_checkpoints=p["n_checkpoints"],
        checkpoint_path=args.out,
        save_final_checkpoint=True,
        resume_from_checkpoint=args.resume,
        logger=LoggingConfig(
            log_to_wandb=args.wandb,
            wandb_project="llm-lens-sae",
            run_name=f"gemma2-2b-{args.model}-L{args.layer}-{d_sae}-{args.preset}",
        ),
    )

    print(
        f"Training {args.arch} SAE: model={MODELS[args.model]} layer=L{args.layer} "
        f"d_sae={d_sae} k={args.k} tokens={tokens:,} device={device} dtype={dtype} dataset={dataset}",
        flush=True,
    )
    runner = LanguageModelSAETrainingRunner(cfg)
    sae = runner.run()
    print(f"Done! Final SAE saved under {args.out}/ (d_sae={sae.cfg.d_sae})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
