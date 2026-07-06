#!/usr/bin/env python3
"""Run a MannersDB experiment from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stars.manners import core as manners


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_repo_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return ROOT / candidate


def apply_dataclass_overrides(obj, values: dict) -> None:
    for key, value in values.items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown config key: {key}")
        setattr(obj, key, value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/manners/fttransformer.json"))
    args = parser.parse_args()

    config = load_json(resolve_repo_path(args.config))
    data = config["data"]

    manners.MAINDIR = resolve_repo_path(data["main_dir"])
    manners.MAIN_GLOB = str(manners.MAINDIR / data["combined_glob"])
    manners.CSV_FEAT = manners.MAINDIR / data["features_csv"]
    manners.CSV_EXPL = manners.MAINDIR / data["explanations_csv"]
    manners.RESULTS_DIR = resolve_repo_path(config["output_dir"])
    manners.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cf = manners.CFConfig()
    apply_dataclass_overrides(cf, config.get("model", {}))

    experiment = config["experiment"]
    epoch_grid = [tuple(pair) for pair in experiment["epoch_grid"]]

    agg, macro_long, epoch_log_df, stage1_long = manners.run_all_nested_epochs(
        cf=cf,
        used_fracs=experiment["used_fracs"],
        n_splits_outer=experiment["n_splits_outer"],
        inner_splits=experiment["inner_splits"],
        epoch_grid=epoch_grid,
        compute_stage1_baseline=experiment.get("compute_stage1_baseline", True),
        select_metric=experiment.get("select_metric", "RMSE_macro"),
    )

    agg.to_csv(manners.RESULTS_DIR / "agg.csv", index=False)
    macro_long.to_csv(manners.RESULTS_DIR / "macro_long.csv", index=False)
    epoch_log_df.to_csv(manners.RESULTS_DIR / "epoch_log.csv", index=False)
    stage1_long.to_csv(manners.RESULTS_DIR / "stage1_long.csv", index=False)
    print(f"Saved results to {manners.RESULTS_DIR}")


if __name__ == "__main__":
    main()
