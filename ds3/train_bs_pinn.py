"""DS3: train the Black-Scholes-only (physics-only, Mode P) PINN.

The network sees no market price: its loss is the Black-Scholes-Merton PDE residual, the
terminal payoff and the far-field boundary. Same configuration as the 4 October run
(src/pinnvol/config.py DEFAULTS["pinn"]); several seeds to measure training variability.

    python ds3/train_bs_pinn.py --seeds 0 1 2 --out ds3/runs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from pinnvol.config import load_config
from pinnvol.pinn.trainer import train_mode_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, default=Path("ds3/runs"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = load_config().raw["pinn"]
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for seed in a.seeds:
        t0 = time.time()
        model, hist, val = train_mode_p(cfg, seed=seed)
        torch.save(model.checkpoint(), a.out / f"pinn_p_seed{seed}.pt")
        (a.out / f"history_seed{seed}.json").write_text(json.dumps(hist.__dict__))
        val["wall_seconds"] = time.time() - t0
        (a.out / f"validation_seed{seed}.json").write_text(json.dumps(val, indent=2))
        print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
