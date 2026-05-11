# Proposed Model Only

This folder is a standalone package for the proposed turbofan RUL pipeline and final report artifacts.

It includes:
- the proposed LightGBM-based training/inference pipeline,
- scripts used to build paper-style comparison artifacts,
- generated final results/tables/figures in `final_package`.

## 1) What was used to build this pipeline

Core stack:
- Python 3.13+
- pandas, numpy
- scikit-learn (metrics and utilities)
- LightGBM (regressor)
- Optuna (hyperparameter tuning)
- matplotlib (plots)

Data source:
- NASA C-MAPSS files (`train_FD001-004.txt`, `test_FD001-004.txt`, `RUL_FD001-004.txt`)

Main code files:
- `src/lightgbm_rul_pipeline.py`: feature engineering, training, scoring, and prediction logic
- `run_proposed_model.py`: CLI runner for FD001/FD002/FD003/FD004 or ALL
- `scripts/generate_paper_results_pack.py`: publication-style tables/plots pack
- `scripts/generate_competitor_comparison_pack.py`: model-vs-model tables/plots (all metrics)

## 2) What was done to obtain the current results

High-level process used:
1. Read C-MAPSS train/test/RUL files for each dataset FD001-FD004.
2. Apply feature engineering in the proposed pipeline:
	 - condition-aware normalization,
	 - temporal features (lag/rolling/slope style features),
	 - RUL target shaping/capping for stable training.
3. Train LightGBM with Optuna-based parameter search.
4. Evaluate with all required metrics:
	 - NASA score (lower is better)
	 - RMSE (lower is better)
	 - MAE (lower is better)
	 - R2 (higher is better)
5. Save per-dataset proposed results JSON files in `final_package/results`.
6. Compare against previously tried baseline models using `leaderboard_all_runs.csv`.
7. Generate final comparison tables and figures in `final_package/model_comparison_pack`.

## 3) Reproducibility commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run proposed model only:

```bash
python run_proposed_model.py --data-dir "../../NASA turbofan/CMaps" --dataset ALL --trials 5 --output-dir final_package/results
```

Generate paper pack:

```bash
python scripts/generate_paper_results_pack.py --proposed-dir final_package/results --output-dir final_package/paper_results
```

Generate full model-vs-proposed comparison pack:

```bash
set PYTHONPATH=%CD%
python scripts/generate_competitor_comparison_pack.py --data-dir "../../NASA turbofan/CMaps" --baseline-csv "../nasa outputs2/final_reports/leaderboard_all_runs.csv" --proposed-results-dir "final_package/results" --output-dir "final_package/model_comparison_pack"
```

PowerShell equivalent:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python scripts/generate_competitor_comparison_pack.py --data-dir "../../NASA turbofan/CMaps" --baseline-csv "../nasa outputs2/final_reports/leaderboard_all_runs.csv" --proposed-results-dir "final_package/results" --output-dir "final_package/model_comparison_pack"
```

## 4) What each table means

Location: `final_package/model_comparison_pack`

- `table_full_model_comparison_metrics.csv`
	- Full matrix of all models x all datasets with NASA, MAE, RMSE, and R2.
- `table_model_average_metrics.csv`
	- Average metric values per model across FD001-FD004.
	- Useful for overall ranking.
- `table_best_model_per_dataset_with_metrics.csv`
	- Best model chosen per dataset with all metrics shown.
- `table_rmse_comparison_by_model_dataset.csv`
	- Pivot table for RMSE by model (rows) and dataset (columns).
- `table_nasa_score_comparison_by_model_dataset.csv`
	- Pivot table for NASA score by model (rows) and dataset (columns).
- `table_proposed_full_metrics.csv`
	- Proposed model only, FD001-FD004, with all four metrics.
- `table_eda_dataset_summary.csv`
	- Dataset-level EDA summary statistics (sample counts/cycle statistics).

## 5) What each figure means

Location: `final_package/model_comparison_pack`

- `fig_rmse_comparison_subplots.png`
	- Dataset-wise bar comparison of model RMSE values.
- `fig_nasa_score_comparison_subplots.png`
	- Dataset-wise bar comparison of model NASA scores.
- `fig_mae_comparison_subplots.png`
	- Dataset-wise bar comparison of model MAE values.
- `fig_r2_comparison_subplots.png`
	- Dataset-wise bar comparison of model R2 values.
- `fig_eda_cycle_stats_bar.png`
	- EDA visualization of cycle statistics across FD001-FD004.

## 6) Value-completeness check (latest)

Validation was run on all generated `table_*.csv` files in `final_package/model_comparison_pack`.

Result:
- 7/7 tables loaded successfully.
- Missing values: 0 in all tables.
- Empty string cells: 0 in all tables.
- Metric fields (`nasa_score`, `mae`, `rmse`, `r2`) are numeric and complete.
- Decimal precision is preserved (not rounded to short display-only values).

## 7) Folder structure (key parts)

- `src/`: proposed model implementation
- `scripts/`: reporting and comparison generation scripts
- `final_package/results/`: proposed model result JSON files
- `final_package/paper_results/`: paper-style outputs
- `final_package/model_comparison_pack/`: full model-vs-model tables and figures

## 8) Citation-ready summary lines (copy into report)

Use these one-line descriptions as table/figure references in your Results section.

Tables:
- `table_full_model_comparison_metrics.csv`: This table reports complete per-dataset performance (NASA, MAE, RMSE, and R2) for every evaluated model, enabling direct model-to-model comparison on FD001-FD004.
- `table_model_average_metrics.csv`: This table summarizes average performance per model across all four datasets to provide an overall ranking view.
- `table_best_model_per_dataset_with_metrics.csv`: This table identifies the top-performing model for each dataset and presents its full metric profile.
- `table_rmse_comparison_by_model_dataset.csv`: This RMSE pivot table highlights dataset-specific regression error differences across models.
- `table_nasa_score_comparison_by_model_dataset.csv`: This NASA-score pivot table highlights dataset-specific prognostics penalty differences across models.
- `table_proposed_full_metrics.csv`: This table reports the proposed model's complete FD001-FD004 metric values for transparent standalone assessment.
- `table_eda_dataset_summary.csv`: This table provides dataset-level EDA statistics that contextualize difficulty and data scale across FD001-FD004.

Figures:
- `fig_rmse_comparison_subplots.png`: These subplots visualize RMSE comparisons per dataset, showing how error magnitude varies by model.
- `fig_nasa_score_comparison_subplots.png`: These subplots visualize NASA score comparisons per dataset, emphasizing practical prognostics penalty behavior.
- `fig_mae_comparison_subplots.png`: These subplots visualize MAE comparisons per dataset, showing absolute prediction error differences by model.
- `fig_r2_comparison_subplots.png`: These subplots visualize R2 comparisons per dataset, showing explained-variance differences by model.
- `fig_eda_cycle_stats_bar.png`: This EDA bar chart compares cycle-statistics characteristics across datasets to support interpretation of performance trends.

