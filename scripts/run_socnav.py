#!/usr/bin/env python3
"""Run a SocNav experiment from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stars.socnav import core as socnav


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
    parser.add_argument("--config", default=str(ROOT / "configs/socnav/gat.json"))
    args = parser.parse_args()

    config = load_json(resolve_repo_path(args.config))

    socnav.RAW_DATA_DIR = resolve_repo_path(config["data"]["raw_data_dir"])
    socnav.RESULTS_DIR = resolve_repo_path(config["output_dir"])
    socnav.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    socnav.CACHE_DIR = resolve_repo_path(config.get("cache_dir", "outputs/socnav/cache"))
    socnav.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    socnav.UNLABELLED_CACHE_PATH = socnav.CACHE_DIR / "socnav_unlabelled_graph_cache.pt"
    socnav.LABELLED_CACHE_PATH = socnav.CACHE_DIR / "socnav_labelled_graph_cache.pt"

    run_config = socnav.RunConfig()
    apply_dataclass_overrides(run_config, config.get("model", {}))

    experiment = config["experiment"]
    epoch_grid = [tuple(pair) for pair in experiment["epoch_grid"]]

    agg, macro_long, epoch_log_df, stage1_long = socnav.run_nested_cv(
        cfg=run_config,
        raw_data_dir=socnav.RAW_DATA_DIR,
        n_splits_outer=experiment["n_splits_outer"],
        inner_splits=experiment["inner_splits"],
        used_fracs=experiment["used_fracs"],
        epoch_grid=epoch_grid,
        select_metric=experiment.get("select_metric", "RMSE_norm"),
        compute_stage1_baseline=experiment.get("compute_stage1_baseline", True),
    )

    out_name = f"nested_{run_config.backbone}"
    agg.to_csv(socnav.RESULTS_DIR / f"{out_name}_agg.csv", index=False)
    macro_long.to_csv(socnav.RESULTS_DIR / f"{out_name}_macro_long.csv", index=False)
    epoch_log_df.to_csv(socnav.RESULTS_DIR / f"{out_name}_epoch_log.csv", index=False)
    stage1_long.to_csv(socnav.RESULTS_DIR / f"{out_name}_stage1_long.csv", index=False)
    print(f"Saved results to {socnav.RESULTS_DIR}")


if __name__ == "__main__":
    main()
