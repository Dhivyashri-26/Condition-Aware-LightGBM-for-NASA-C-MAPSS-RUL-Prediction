from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.lightgbm_rul_pipeline import train_model


BASE_COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "setting_1",
    "setting_2",
    "TRA",
    "T2",
    "T24",
    "T30",
    "T50",
    "P2",
    "P15",
    "P30",
    "Nf",
    "Nc",
    "epr",
    "Ps30",
    "phi",
    "NRf",
    "NRc",
    "BPR",
    "farB",
    "htBleed",
    "Nf_dmd",
    "PCNfR_dmd",
    "W31",
    "W32",
]


def _read_cmaps_file(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, :26].copy()
    df.columns = BASE_COLUMNS
    return df


def load_cmaps_raw(data_dir: Path, dataset_id: str) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    train_df = _read_cmaps_file(data_dir / f"train_{dataset_id}.txt")
    test_df = _read_cmaps_file(data_dir / f"test_{dataset_id}.txt")
    rul = pd.read_csv(data_dir / f"RUL_{dataset_id}.txt", header=None)[0].tolist()
    return train_df, test_df, rul


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run only the proposed LightGBM-improved pipeline")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to NASA C-MAPSS CMaps directory")
    parser.add_argument("--dataset", type=str, default="ALL", choices=["FD001", "FD002", "FD003", "FD004", "ALL"])
    parser.add_argument("--trials", type=int, default=5, help="Optuna trial count")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def run_one_dataset(data_dir: Path, dataset_id: str, trials: int, seed: int, output_dir: Path) -> dict:
    train_df, test_df, test_rul = load_cmaps_raw(data_dir, dataset_id)
    _, _, report = train_model(
        train_df=train_df,
        test_df=test_df,
        test_rul=test_rul,
        dataset_id=dataset_id,
        n_trials=trials,
        random_state=seed,
    )

    out_file = output_dir / f"results_{dataset_id}.json"
    out_file.write_text(json.dumps([report], indent=2), encoding="utf-8")
    print(f"Saved: {out_file}")
    print(report)
    return report


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["FD001", "FD002", "FD003", "FD004"] if args.dataset == "ALL" else [args.dataset]

    all_reports = []
    for ds in datasets:
        print(f"\nRunning proposed pipeline for {ds}")
        all_reports.append(run_one_dataset(data_dir, ds, args.trials, args.seed, output_dir))

    mean_nasa = sum(float(r["test_nasa_score"]) for r in all_reports) / len(all_reports)
    summary = {
        "model": "lightgbm_improved",
        "datasets": datasets,
        "mean_test_nasa_score": mean_nasa,
        "trial_count": args.trials,
    }

    summary_file = output_dir / "proposed_model_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {summary_file}")


if __name__ == "__main__":
    main()
