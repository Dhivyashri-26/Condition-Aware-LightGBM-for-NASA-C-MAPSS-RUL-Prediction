# Paper Results Pack

## Key findings
- Mean NASA score of proposed model across FD001-FD004: 3896.238
- Mean NASA score of best competing model per dataset: 25524.499
- Relative gain of proposed model vs best competing model average: 84.74%

## Included tables
- table_proposed_by_dataset.csv
- table_proposed_vs_best_other.csv
- table_model_average_comparison.csv
- table_nasa_matrix.csv
- table_dataset_ranks.csv

## Included figures
- fig01_baseline_vs_proposed_grouped_bar.png
- fig02_proposed_vs_best_other.png
- fig03_model_mean_nasa_bar.png
- fig04_nasa_heatmap.png
- fig05_proposed_cv_vs_test.png
- fig06_parity_best_other_vs_proposed.png
- fig07_dual_line_gap_comparison.png

## Suggested additional figure for camera-ready version
- Actual vs Predicted scatter and residual plot for each dataset (requires storing y_true and y_pred arrays from inference).

## Proposed model results table (copy-ready)
| dataset   |   nasa_score |   best_cv_nasa |   rul_cap |   mean_predicted_rul |
|:----------|-------------:|---------------:|----------:|---------------------:|
| FD001     |      676.186 |        32987.7 |       125 |              78.3638 |
| FD002     |     5836.23  |        97444.4 |       120 |              73.2314 |
| FD003     |      470.822 |        30946.3 |       120 |              78.9    |
| FD004     |     8601.71  |        69089.9 |       110 |              76.6275 |