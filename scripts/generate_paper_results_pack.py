from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-ready tables and figures for RUL results.")
    parser.add_argument(
        "--proposed-dir",
        type=str,
        default="outputs/best_overall_final",
        help="Directory containing proposed model results (either best_overall_final_leaderboard.csv or results_FD00X.json files).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/paper_results_pack",
        help="Directory where paper tables/figures will be saved.",
    )
    return parser.parse_args()


def _load_data(proposed_dir: Path) -> dict[str, pd.DataFrame]:
    leaderboard = pd.read_csv(BASE_DIR / "outputs" / "final_reports" / "leaderboard_all_runs.csv")
    model_avg = pd.read_csv(BASE_DIR / "outputs" / "final_reports" / "generalization_model_average.csv")

    csv_file = proposed_dir / "best_overall_final_leaderboard.csv"
    if csv_file.exists():
        proposed_ds = pd.read_csv(csv_file)
        with open(proposed_dir / "best_overall_final_average.json", "r", encoding="utf-8") as f:
            proposed_avg = json.load(f)
    else:
        rows = []
        for ds in ["FD001", "FD002", "FD003", "FD004"]:
            fpath = proposed_dir / f"results_{ds}.json"
            rec = json.loads(fpath.read_text(encoding="utf-8"))[0]
            rows.append(
                {
                    "dataset": ds,
                    "model": rec.get("model", "lightgbm_improved"),
                    "best_rul_cap": rec["best_rul_cap"],
                    "optuna_best_val_nasa": rec["optuna_best_val_nasa"],
                    "test_nasa_score": rec["test_nasa_score"],
                    "test_pred_mean": rec["test_pred_mean"],
                }
            )
        proposed_ds = pd.DataFrame(rows)
        proposed_avg = {
            "model": "lightgbm_improved",
            "mean_test_nasa_score": float(proposed_ds["test_nasa_score"].mean()),
            "mean_optuna_best_val_nasa": float(proposed_ds["optuna_best_val_nasa"].mean()),
        }

    return {
        "leaderboard": leaderboard,
        "model_avg": model_avg,
        "proposed_ds": proposed_ds,
        "proposed_avg": pd.DataFrame([proposed_avg]),
    }


def _build_tables(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    leaderboard = data["leaderboard"].copy()
    proposed_ds = data["proposed_ds"].copy()
    model_avg = data["model_avg"].copy()

    # Table A: Proposed model results by dataset.
    proposed_results = proposed_ds[["dataset", "test_nasa_score", "optuna_best_val_nasa", "best_rul_cap", "test_pred_mean"]].copy()
    proposed_results = proposed_results.rename(
        columns={
            "test_nasa_score": "nasa_score",
            "optuna_best_val_nasa": "best_cv_nasa",
            "best_rul_cap": "rul_cap",
            "test_pred_mean": "mean_predicted_rul",
        }
    )
    proposed_results = proposed_results.sort_values("dataset").reset_index(drop=True)

    # Table B: Proposed vs best competing model for each dataset.
    merged = leaderboard.merge(
        proposed_ds[["dataset", "test_nasa_score"]].rename(columns={"test_nasa_score": "proposed_nasa"}),
        on="dataset",
        how="left",
    )
    non_proposed = merged[merged["model"] != "lightgbm_improved"]
    best_other = non_proposed.sort_values(["dataset", "nasa_score"]).groupby("dataset", as_index=False).first()

    comp = best_other[["dataset", "model", "nasa_score", "proposed_nasa"]].copy()
    comp = comp.rename(columns={"model": "best_other_model", "nasa_score": "best_other_nasa"})
    comp["delta_nasa_proposed_minus_other"] = comp["proposed_nasa"] - comp["best_other_nasa"]
    comp["improvement_percent_vs_other"] = (
        (comp["best_other_nasa"] - comp["proposed_nasa"]) / comp["best_other_nasa"] * 100.0
    )

    # Table C: Model-wise average generalization comparison with proposed included.
    proposed_mean = float(data["proposed_avg"].loc[0, "mean_test_nasa_score"])
    model_avg_comp = model_avg[["model", "mean_nasa", "mean_mae", "mean_rmse", "mean_r2"]].copy()
    model_avg_comp = pd.concat(
        [
            model_avg_comp,
            pd.DataFrame(
                [
                    {
                        "model": "lightgbm_improved_proposed",
                        "mean_nasa": proposed_mean,
                        "mean_mae": np.nan,
                        "mean_rmse": np.nan,
                        "mean_r2": np.nan,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    model_avg_comp = model_avg_comp.sort_values("mean_nasa", ascending=True).reset_index(drop=True)

    # Table D: Full per-dataset per-model NASA matrix.
    nasa_matrix = leaderboard.pivot(index="dataset", columns="model", values="nasa_score").reset_index()

    # Table E: Rank table (rank within each dataset by NASA; 1 is best).
    rank_df = leaderboard[["dataset", "model", "nasa_score"]].copy()
    rank_df["rank_in_dataset"] = rank_df.groupby("dataset")["nasa_score"].rank(method="min", ascending=True).astype(int)
    rank_table = rank_df.sort_values(["dataset", "rank_in_dataset", "model"]).reset_index(drop=True)

    return {
        "table_proposed_by_dataset": proposed_results,
        "table_proposed_vs_best_other": comp.sort_values("dataset").reset_index(drop=True),
        "table_model_average_comparison": model_avg_comp,
        "table_nasa_matrix": nasa_matrix,
        "table_dataset_ranks": rank_table,
    }


def _plot_grouped_bars_proposed_vs_baseline(proposed: pd.DataFrame, leaderboard: pd.DataFrame, output_dir: Path) -> None:
    baseline = leaderboard[leaderboard["model"] == "lightgbm"].sort_values("dataset")
    p = proposed.sort_values("dataset")

    x = np.arange(len(p))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    ax.bar(x - width / 2, baseline["nasa_score"], width=width, label="LightGBM baseline", color="#6B7280")
    ax.bar(x + width / 2, p["test_nasa_score"], width=width, label="Proposed LightGBM improved", color="#0EA5E9")

    ax.set_title("NASA Score by Dataset: Baseline vs Proposed")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("NASA score (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(p["dataset"].tolist())
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    fig.tight_layout()

    fig.savefig(output_dir / "fig01_baseline_vs_proposed_grouped_bar.png", bbox_inches="tight")
    plt.close(fig)


def _plot_proposed_vs_best_other(comp: pd.DataFrame, output_dir: Path) -> None:
    x = np.arange(len(comp))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    ax.bar(x - width / 2, comp["best_other_nasa"], width=width, label="Best competing model", color="#F59E0B")
    ax.bar(x + width / 2, comp["proposed_nasa"], width=width, label="Proposed model", color="#10B981")

    ax.set_title("Proposed Model vs Best Competitor per Dataset")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("NASA score (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(comp["dataset"].tolist())
    ax.legend(frameon=False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)

    for i, row in comp.iterrows():
        delta = row["delta_nasa_proposed_minus_other"]
        ax.text(i, max(row["best_other_nasa"], row["proposed_nasa"]) * 1.01, f"{delta:+.0f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "fig02_proposed_vs_best_other.png", bbox_inches="tight")
    plt.close(fig)


def _plot_model_average_bar(model_avg_comp: pd.DataFrame, output_dir: Path) -> None:
    df = model_avg_comp.sort_values("mean_nasa", ascending=True).copy()

    colors = ["#DC2626" if m == "lightgbm_improved_proposed" else "#475569" for m in df["model"]]

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=220)
    bars = ax.bar(df["model"], df["mean_nasa"], color=colors)
    ax.set_title("Mean NASA Score Across Datasets by Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean NASA score (lower is better)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.005, f"{h:.0f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "fig03_model_mean_nasa_bar.png", bbox_inches="tight")
    plt.close(fig)


def _plot_nasa_heatmap(leaderboard: pd.DataFrame, output_dir: Path) -> None:
    mat = leaderboard.pivot(index="dataset", columns="model", values="nasa_score")
    vals = mat.values.astype(float)

    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=220)
    im = ax.imshow(vals, cmap="YlGnBu", aspect="auto")

    ax.set_title("NASA Score Heatmap (Dataset x Model)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Dataset")
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns.tolist(), rotation=30, ha="right")
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(mat.index.tolist())

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat.values[i, j]:.0f}", ha="center", va="center", fontsize=7, color="#111827")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("NASA score")

    fig.tight_layout()
    fig.savefig(output_dir / "fig04_nasa_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def _plot_proposed_validation_vs_test(proposed: pd.DataFrame, output_dir: Path) -> None:
    p = proposed.sort_values("dataset").copy()
    x = np.arange(len(p))

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=220)
    ax.plot(x, p["optuna_best_val_nasa"], marker="o", linewidth=2, color="#7C3AED", label="Best CV NASA (Optuna)")
    ax.plot(x, p["test_nasa_score"], marker="s", linewidth=2, color="#059669", label="Test NASA")

    ax.set_title("Proposed Model: Validation vs Test NASA")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("NASA score (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(p["dataset"].tolist())
    ax.grid(linestyle="--", linewidth=0.6, alpha=0.4)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_dir / "fig05_proposed_cv_vs_test.png", bbox_inches="tight")
    plt.close(fig)


def _plot_parity_scatter_best_other_vs_proposed(comp: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 6.0), dpi=220)
    x = comp["best_other_nasa"].to_numpy()
    y = comp["proposed_nasa"].to_numpy()

    ax.scatter(x, y, s=70, color="#0284C7", alpha=0.85, edgecolor="#0F172A", linewidth=0.5)

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#991B1B", linewidth=1.4, label="Parity line (y=x)")

    for _, row in comp.iterrows():
        ax.annotate(row["dataset"], (row["best_other_nasa"], row["proposed_nasa"]), textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax.set_title("Parity Plot: Best Competitor vs Proposed")
    ax.set_xlabel("Best competing NASA score")
    ax.set_ylabel("Proposed model NASA score")
    ax.legend(frameon=False)
    ax.grid(linestyle="--", linewidth=0.6, alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_dir / "fig06_parity_best_other_vs_proposed.png", bbox_inches="tight")
    plt.close(fig)


def _plot_dual_line_dataset_comparison(comp: pd.DataFrame, output_dir: Path) -> None:
    c = comp.sort_values("dataset").copy()
    x = np.arange(len(c))

    fig, ax = plt.subplots(figsize=(10.2, 5.8), dpi=220)
    ax.plot(x, c["best_other_nasa"], marker="o", linewidth=2.1, color="#B45309", label="Best competing model")
    ax.plot(x, c["proposed_nasa"], marker="s", linewidth=2.1, color="#1D4ED8", label="Proposed model")

    ax.fill_between(x, c["best_other_nasa"], c["proposed_nasa"], color="#60A5FA", alpha=0.12)

    ax.set_title("Dataset-wise Comparison with Gap Highlight")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("NASA score (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(c["dataset"].tolist())
    ax.grid(linestyle="--", linewidth=0.6, alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig07_dual_line_gap_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _write_markdown_summary(tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    comp = tables["table_proposed_vs_best_other"]
    proposed = tables["table_proposed_by_dataset"]

    avg_other = comp["best_other_nasa"].mean()
    avg_prop = comp["proposed_nasa"].mean()
    pct = (avg_other - avg_prop) / avg_other * 100.0

    lines = [
        "# Paper Results Pack",
        "",
        "## Key findings",
        f"- Mean NASA score of proposed model across FD001-FD004: {avg_prop:.3f}",
        f"- Mean NASA score of best competing model per dataset: {avg_other:.3f}",
        f"- Relative gain of proposed model vs best competing model average: {pct:.2f}%",
        "",
        "## Included tables",
        "- table_proposed_by_dataset.csv",
        "- table_proposed_vs_best_other.csv",
        "- table_model_average_comparison.csv",
        "- table_nasa_matrix.csv",
        "- table_dataset_ranks.csv",
        "",
        "## Included figures",
        "- fig01_baseline_vs_proposed_grouped_bar.png",
        "- fig02_proposed_vs_best_other.png",
        "- fig03_model_mean_nasa_bar.png",
        "- fig04_nasa_heatmap.png",
        "- fig05_proposed_cv_vs_test.png",
        "- fig06_parity_best_other_vs_proposed.png",
        "- fig07_dual_line_gap_comparison.png",
        "",
        "## Suggested additional figure for camera-ready version",
        "- Actual vs Predicted scatter and residual plot for each dataset (requires storing y_true and y_pred arrays from inference).",
        "",
        "## Proposed model results table (copy-ready)",
        proposed.to_markdown(index=False),
    ]

    (output_dir / "README_paper_results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    proposed_dir = (BASE_DIR / args.proposed_dir).resolve() if not Path(args.proposed_dir).is_absolute() else Path(args.proposed_dir)
    output_dir = (BASE_DIR / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    data = _load_data(proposed_dir)
    tables = _build_tables(data)

    for name, df in tables.items():
        df.to_csv(output_dir / f"{name}.csv", index=False)

    _plot_grouped_bars_proposed_vs_baseline(data["proposed_ds"], data["leaderboard"], output_dir)
    _plot_proposed_vs_best_other(tables["table_proposed_vs_best_other"], output_dir)
    _plot_model_average_bar(tables["table_model_average_comparison"], output_dir)
    _plot_nasa_heatmap(data["leaderboard"], output_dir)
    _plot_proposed_validation_vs_test(data["proposed_ds"], output_dir)
    _plot_parity_scatter_best_other_vs_proposed(tables["table_proposed_vs_best_other"], output_dir)
    _plot_dual_line_dataset_comparison(tables["table_proposed_vs_best_other"], output_dir)

    _write_markdown_summary(tables, output_dir)

    print(f"Paper results pack generated in: {output_dir}")


if __name__ == "__main__":
    main()
