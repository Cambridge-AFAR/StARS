#!/usr/bin/env python3
"""Run data-level smoke experiments for every backbone."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

MANNERS_CONFIGS = [
    "configs/manners/mlp_smoke.json",
    "configs/manners/dcnv2_smoke.json",
    "configs/manners/resmlp_smoke.json",
    "configs/manners/fttransformer_smoke.json",
    "configs/manners/grace_ae_smoke.json",
]

SOCNAV_CONFIGS = [
    "configs/socnav/gcn_smoke.json",
    "configs/socnav/gat_smoke.json",
    "configs/socnav/graphsage_smoke.json",
    "configs/socnav/gin_smoke.json",
    "configs/socnav/rgcn_smoke.json",
    "configs/socnav/ggnn_smoke.json",
]


def run(command: list[str]) -> None:
    print(f"\n[RUN] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["all", "manners", "socnav"],
        default="all",
        help="Which group of smoke experiments to run.",
    )
    args = parser.parse_args()

    if args.dataset in ("all", "manners"):
        for config in MANNERS_CONFIGS:
            run([sys.executable, "scripts/run_manners.py", "--config", config])

    if args.dataset in ("all", "socnav"):
        for config in SOCNAV_CONFIGS:
            run([sys.executable, "scripts/run_socnav.py", "--config", config])

    print("\n[OK] All requested data-level smoke experiments completed.")


if __name__ == "__main__":
    main()

