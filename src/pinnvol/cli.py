"""Command-line entry point: ``python -m pinnvol <command> -c <config.yaml>``.

Commands (run in this order, or ``all``):

* ``synth``        write a synthetic dataset in the cleaned-data schema (for testing)
* ``fetch-rates``  download FRED Treasury yields into ``paths.rates_dir``
* ``prepare``      build the filtered option panel with r, q, F and market IV
* ``vol``          walk-forward GARCH / HAR / LSTM forecasts and lagged IV; attach to options
* ``adjust``       add smile- / risk-premium-adjusted inputs to an existing panel (no refitting)
* ``train-pinn``   train the physics-only (Mode P) PINN and validate it against Black-Scholes
* ``price``        price the test sample with every engine and volatility input
* ``evaluate``     write the metric tables, Diebold-Mariano tests and report.md
* ``all``          prepare, vol, train-pinn, price, evaluate
"""
from __future__ import annotations

import argparse
import io
import sys
import time

import numpy as np
import torch

from .config import load_config


class TimestampedStream(io.TextIOBase):
    """Prefix every output line with wall-clock time and elapsed time, flushing per line.

    Output redirected to a file is otherwise block-buffered, so a long stage can run for
    an hour with an empty log; this writes each line as soon as it is complete.
    """

    def __init__(self, stream: io.TextIOBase, t0: float) -> None:
        self.stream, self.t0, self.at_line_start = stream, t0, True

    def write(self, s: str) -> int:
        for part in s.splitlines(keepends=True):
            if self.at_line_start:
                el = int(time.time() - self.t0)
                self.stream.write(f"[{time.strftime('%H:%M:%S')} +{el // 3600}:{el % 3600 // 60:02d}:{el % 60:02d}] ")
            self.stream.write(part)
            self.at_line_start = part.endswith("\n")
        self.stream.flush()
        return len(s)

    def flush(self) -> None:
        self.stream.flush()


def run_info(command: str) -> dict:
    """Code version, package versions and hardware, recorded in each run folder."""
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                                  timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    pkgs = {}
    for p in ("pinnvol", "torch", "numpy", "pandas", "scipy", "pyyaml"):
        try:
            pkgs[p] = version(p)
        except PackageNotFoundError:
            pkgs[p] = None
    return {"command": command, "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "packages": pkgs, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform()}


def _record_run_info(out_dir, command: str) -> None:  # type: ignore[no-untyped-def]
    """Append this command's run info to ``<output_dir>/run_info.json`` (one entry per stage run)."""
    import json

    path = out_dir / "run_info.json"
    try:
        history = json.loads(path.read_text()) if path.exists() else []
    except json.JSONDecodeError:
        history = []
    history.append(run_info(command))
    path.write_text(json.dumps(history, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="pinnvol", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["synth", "fetch-rates", "prepare", "vol", "adjust", "train-pinn", "price", "evaluate", "all"])
    ap.add_argument("-c", "--config", default=None, help="YAML config (merged over the defaults)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    ap.add_argument("--no-timestamps", action="store_true", help="plain log lines")
    a = ap.parse_args(argv)
    if not a.no_timestamps and not isinstance(sys.stdout, TimestampedStream):
        sys.stdout = TimestampedStream(sys.stdout, time.time())
    cfg = load_config(a.config)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    cfg.dump(cfg.output_dir / "config_used.yaml")
    _record_run_info(cfg.output_dir, a.command)
    t0 = time.time()

    if a.command == "synth":
        from .data.synthetic import make_synthetic_dataset
        make_synthetic_dataset(cfg.paths.data_dir, cfg.paths.rates_dir, **cfg.raw.get("synthetic", {}))
    elif a.command == "fetch-rates":
        from .data.rates import download_fred
        download_fred(list(cfg.rates.series), cfg.paths.rates_dir)
    else:
        from .pipeline import adjust_volatility, build_volatility, evaluate, prepare_panel, price_test, train_pinn
        steps = ["prepare", "vol", "train-pinn", "price", "evaluate"] if a.command == "all" else [a.command]
        for s in steps:
            print(f"==> {s}")
            {"prepare": prepare_panel, "vol": build_volatility, "adjust": adjust_volatility, "train-pinn": train_pinn,
             "price": price_test, "evaluate": evaluate}[s](cfg)
    print(f"done in {time.time() - t0:.0f}s; outputs in {cfg.output_dir}")


if __name__ == "__main__":
    main()
