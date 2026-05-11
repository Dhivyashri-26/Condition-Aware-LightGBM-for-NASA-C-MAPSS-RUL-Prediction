from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.lightgbm_rul_pipeline import FeatureEngineer, nasa_score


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate model-vs-proposed comparison tables and figures.")
    parser.add_argument("--data-dir", type=str, required=True, help="Path to C-MAPSS CMaps directory")
    parser.add_argument("--baseline-csv", type=str, required=True, help="Path to leaderboard_all_runs.csv")
    parser.add_argument("--proposed-results-dir", type=str, required=True, help="Directory containing results_FD00X.json")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for tables and figures")
    return parser.parse_args()


def _read_cmaps_file(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, :26].copy()
    df.columns = BASE_COLUMNS
    return df


def load_cmaps_raw(data_dir: Path, dataset_id: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    train_df = _read_cmaps_file(data_dir / f"train_{dataset_id}.txt")
    test_df = _read_cmaps_file(data_dir / f"test_{dataset_id}.txt")
    rul = pd.read_csv(data_dir / f"RUL_{dataset_id}.txt", header=None)[0].to_numpy(dtype=float)
    return train_df, test_df, rul


def _build_feature_engineer(dataset_id: str) -> FeatureEngineer:
    if dataset_id == "FD004":
        rolling_windows = (5, 10, 20)
        lag_steps = (1, 5, 10)
        slope_window = 10
        condition_round = 2
        condition_min_count = 5
    elif dataset_id == "FD002":
        rolling_windows = (5, 10, 15)
        lag_steps = (1, 5, 10)
        slope_window = 10
        condition_round = 2
        condition_min_count = 3
    else:
        rolling_windows = (5, 10, 20)
        lag_steps = (1, 5, 10)
        slope_window = 10
        condition_round = 2
        condition_min_count = 1

    return FeatureEngineer(
        unit_col="unit_number",
        cycle_col="time_in_cycles",
        target_col="RUL",
        op_cols=("setting_1", "setting_2", "TRA"),
        rolling_windows=rolling_windows,
        lag_steps=lag_steps,
        slope_window=slope_window,
        normalize_by_condition=True,
        condition_round=condition_round,
        condition_min_count=condition_min_count,
        dataset_id=dataset_id,
    )


def _compute_proposed_metrics_for_dataset(data_dir: Path, results_dir: Path, dataset_id: str) -> dict:
    result_path = results_dir / f"results_{dataset_id}.json"
    rec = json.loads(result_path.read_text(encoding="utf-8"))[0]

    best_params = dict(rec["best_params"])
    best_cap = int(rec["best_rul_cap"])

    # Ensure objective is usable for constructor.
    if not isinstance(best_params.get("objective"), str):
        best_params["objective"] = "regression"

    train_df, test_df, test_rul = load_cmaps_raw(data_dir, dataset_id)
    fe = _build_feature_engineer(dataset_id)

    train_feat = fe.fit_transform_train(train_df, rul_cap=best_cap)
    test_feat = fe.transform_test_last_cycle(test_df, test_rul)

    feature_cols = fe.feature_columns(train_feat)
    x_train = train_feat[feature_cols].copy()
    y_train = np.minimum(train_feat["RUL"].to_numpy(dtype=float), float(best_cap))

    x_test = test_feat[feature_cols].copy()
    y_test = test_feat["RUL"].to_numpy(dtype=float)

    model = LGBMRegressor(**best_params)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    return {
        "dataset": dataset_id,
        "model": "proposed_lightgbm_improved",
        "nasa_score": float(nasa_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
        "r2": float(r2_score(y_test, preds)),
    }


def _make_subplots_metric(df: pd.DataFrame, metric: str, title: str, y_label: str, out_file: Path) -> None:
    datasets = ["FD001", "FD002", "FD003", "FD004"]
    colors = {
        "gru": "#d62728",
        "stacked_gru": "#ff7f0e",
        "lstm": "#1f77b4",
        "lstm_gru": "#17becf",
        "attention": "#bcbd22",
        "transformer": "#2ca02c",
        "lightgbm": "#8c564b",
        "proposed_lightgbm_improved": "#d100d1",
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=220)
    axes = axes.flatten()

    for i, ds in enumerate(datasets):
        sub = df[df["dataset"] == ds].sort_values(metric, ascending=(metric != "r2"))
        methods = sub["model"].tolist()
        vals = sub[metric].tolist()
        bar_colors = [colors.get(m, "#6b7280") for m in methods]

        axes[i].bar(methods, vals, color=bar_colors)
        axes[i].set_title(ds)
        axes[i].set_ylabel(y_label)
        axes[i].tick_params(axis="x", rotation=30)
        axes[i].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)


def _build_eda_summary(data_dir: Path) -> pd.DataFrame:
    rows = []
    for ds in ["FD001", "FD002", "FD003", "FD004"]:
        train_df, test_df, _ = load_cmaps_raw(data_dir, ds)
        train_cycle_max = train_df.groupby("unit_number")["time_in_cycles"].max()
        rows.append(
            {
                "dataset": ds,
                "train_units": int(train_df["unit_number"].nunique()),
                "test_units": int(test_df["unit_number"].nunique()),
                "avg_train_cycles": float(train_cycle_max.mean()),
                "median_train_cycles": float(train_cycle_max.median()),
                "max_train_cycles": int(train_cycle_max.max()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    baseline_csv = Path(args.baseline_csv)
    proposed_results_dir = Path(args.proposed_results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(baseline_csv)

    proposed_rows = [
        _compute_proposed_metrics_for_dataset(data_dir, proposed_results_dir, ds)
        for ds in ["FD001", "FD002", "FD003", "FD004"]
    ]
    proposed = pd.DataFrame(proposed_rows)

    full = pd.concat([baseline, proposed], ignore_index=True)

    full_sorted = full.sort_values(["dataset", "nasa_score", "rmse"]).reset_index(drop=True)
    full_sorted.to_csv(output_dir / "table_full_model_comparison_metrics.csv", index=False)

    avg = (
        full.groupby("model", as_index=False)[["nasa_score", "mae", "rmse", "r2"]]
        .mean()
        .sort_values("nasa_score")
        .reset_index(drop=True)
    )
    avg.to_csv(output_dir / "table_model_average_metrics.csv", index=False)

    best_per_dataset = full.sort_values(["dataset", "nasa_score"]).groupby("dataset", as_index=False).first()
    best_per_dataset.to_csv(output_dir / "table_best_model_per_dataset_with_metrics.csv", index=False)

    rmse_pivot = full.pivot(index="model", columns="dataset", values="rmse").reset_index()
    rmse_pivot.to_csv(output_dir / "table_rmse_comparison_by_model_dataset.csv", index=False)

    score_pivot = full.pivot(index="model", columns="dataset", values="nasa_score").reset_index()
    score_pivot.to_csv(output_dir / "table_nasa_score_comparison_by_model_dataset.csv", index=False)

    proposed.to_csv(output_dir / "table_proposed_full_metrics.csv", index=False)

    _make_subplots_metric(
        full,
        metric="rmse",
        title="RMSE Comparison of Tried Models Across Datasets",
        y_label="RMSE",
        out_file=output_dir / "fig_rmse_comparison_subplots.png",
    )
    _make_subplots_metric(
        full,
        metric="nasa_score",
        title="NASA Score Comparison of Tried Models Across Datasets",
        y_label="NASA Score",
        out_file=output_dir / "fig_nasa_score_comparison_subplots.png",
    )
    _make_subplots_metric(
        full,
        metric="mae",
        title="MAE Comparison of Tried Models Across Datasets",
        y_label="MAE",
        out_file=output_dir / "fig_mae_comparison_subplots.png",
    )
    _make_subplots_metric(
        full,
        metric="r2",
        title="R2 Comparison of Tried Models Across Datasets",
        y_label="R2",
        out_file=output_dir / "fig_r2_comparison_subplots.png",
    )

    eda = _build_eda_summary(data_dir)
    eda.to_csv(output_dir / "table_eda_dataset_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=220)
    x = np.arange(len(eda))
    width = 0.38
    ax.bar(x - width / 2, eda["avg_train_cycles"], width=width, label="Avg train cycles", color="#2563eb")
    ax.bar(x + width / 2, eda["max_train_cycles"], width=width, label="Max train cycles", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels(eda["dataset"].tolist())
    ax.set_ylabel("Cycles")
    ax.set_title("EDA: Train Cycle Statistics by Dataset")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_eda_cycle_stats_bar.png", bbox_inches="tight")
    plt.close(fig)

    readme = [
        "# Model Comparison Pack",
        "",
        "This pack compares all tried models vs the proposed model using NASA score, MAE, RMSE, and R2.",
        "",
        "## Main tables",
        "- table_full_model_comparison_metrics.csv",
        "- table_model_average_metrics.csv",
        "- table_best_model_per_dataset_with_metrics.csv",
        "- table_rmse_comparison_by_model_dataset.csv",
        "- table_nasa_score_comparison_by_model_dataset.csv",
        "- table_proposed_full_metrics.csv",
        "",
        "## Figures",
        "- fig_rmse_comparison_subplots.png",
        "- fig_nasa_score_comparison_subplots.png",
        "- fig_mae_comparison_subplots.png",
        "- fig_r2_comparison_subplots.png",
        "- fig_eda_cycle_stats_bar.png",
        "",
        "## EDA",
        "- table_eda_dataset_summary.csv",
    ]
    (output_dir / "README_model_comparison.md").write_text("\n".join(readme), encoding="utf-8")

    print(f"Model comparison pack generated in: {output_dir}")


if __name__ == "__main__":
    main()
