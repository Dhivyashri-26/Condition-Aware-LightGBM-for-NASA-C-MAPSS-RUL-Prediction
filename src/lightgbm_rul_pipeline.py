from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA C-MAPSS asymmetric score. Lower is better."""
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    residual = np.clip(residual, -50.0, 50.0)
    score = np.where(residual >= 0, np.exp(residual / 13.0) - 1.0, np.exp(-residual / 10.0) - 1.0)
    return float(np.sum(score))


def nasa_asymmetric_objective(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth surrogate objective for LightGBM that penalizes overestimation more strongly."""
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    residual = np.clip(residual, -50.0, 50.0)

    grad = np.where(
        residual >= 0,
        np.exp(residual / 13.0) / 13.0,
        -np.exp(-residual / 10.0) / 10.0,
    )
    hess = np.where(
        residual >= 0,
        np.exp(residual / 13.0) / (13.0**2),
        np.exp(-residual / 10.0) / (10.0**2),
    )
    return grad, hess


def nasa_eval_metric(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
    return "nasa_score", nasa_score(y_true, y_pred), False


@dataclass
class FeatureEngineer:
    """Feature engineering for C-MAPSS RUL prediction."""

    unit_col: str = "unit_number"
    cycle_col: str = "time_in_cycles"
    target_col: str = "RUL"
    op_cols: tuple[str, str, str] = ("setting_1", "setting_2", "TRA")
    sensor_cols: Sequence[str] | None = None
    rolling_windows: tuple[int, ...] = (5, 10)
    lag_steps: tuple[int, ...] = (1, 5)
    slope_window: int = 5
    normalize_by_condition: bool = True
    condition_round: int = 3
    condition_min_count: int = 1
    dataset_id: str | None = None

    sensor_cols_: list[str] = field(init=False, default_factory=list)
    feature_cols_: list[str] = field(init=False, default_factory=list)
    condition_stats_: dict[str, tuple[pd.Series, pd.Series]] = field(init=False, default_factory=dict)
    global_mean_: pd.Series | None = field(init=False, default=None)
    global_std_: pd.Series | None = field(init=False, default=None)

    def fit(self, train_df: pd.DataFrame) -> FeatureEngineer:
        blocked = {self.unit_col, self.cycle_col, self.target_col, *self.op_cols}
        if self.sensor_cols is None:
            self.sensor_cols_ = [c for c in train_df.columns if c not in blocked]
        else:
            self.sensor_cols_ = list(self.sensor_cols)

        self.feature_cols_ = []
        if self.normalize_by_condition:
            condition_key = self._condition_key(train_df)
            self.global_mean_ = train_df[self.sensor_cols_].mean()
            self.global_std_ = train_df[self.sensor_cols_].std(ddof=0).replace(0, 1.0)
            self.condition_stats_ = {}
            for key, group in train_df.groupby(condition_key):
                if len(group) >= self.condition_min_count:
                    mean = group[self.sensor_cols_].mean()
                    std = group[self.sensor_cols_].std(ddof=0).replace(0, 1.0)
                    self.condition_stats_[str(key)] = (mean, std)
        return self

    def _condition_key(self, df: pd.DataFrame) -> pd.Series:
        present_op_cols = [c for c in self.op_cols if c in df.columns]
        if not present_op_cols:
            return pd.Series(["global"] * len(df), index=df.index)
        rounded = df.loc[:, present_op_cols].round(self.condition_round)
        return rounded.astype(str).apply(lambda row: "|".join(row.values.tolist()), axis=1)

    @staticmethod
    def _slope(values: np.ndarray) -> float:
        values = np.asarray(values, dtype=float)
        if values.size < 2:
            return 0.0
        x = np.arange(values.size, dtype=float)
        x = x - x.mean()
        y = values - values.mean()
        denom = float(np.dot(x, x))
        if denom == 0.0:
            return 0.0
        return float(np.dot(x, y) / denom)

    def _apply_condition_normalization(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.normalize_by_condition:
            return df

        out = df.copy()
        out[self.sensor_cols_] = out[self.sensor_cols_].astype(float)
        keys = self._condition_key(out)
        for key in keys.unique():
            mask = keys == key
            mean, std = self.condition_stats_.get(str(key), (self.global_mean_, self.global_std_))
            if mean is None or std is None:
                continue
            out.loc[mask, self.sensor_cols_] = (out.loc[mask, self.sensor_cols_] - mean) / std
        return out

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        grouped = out.groupby(self.unit_col, group_keys=False)

        for sensor in self.sensor_cols_:
            for lag in self.lag_steps:
                lag_col = f"{sensor}_lag_{lag}"
                out[lag_col] = grouped[sensor].shift(lag)

        return out

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        grouped = out.groupby(self.unit_col, group_keys=False)

        for sensor in self.sensor_cols_:
            series = grouped[sensor]
            for window in self.rolling_windows:
                out[f"{sensor}_roll_mean_{window}"] = (
                    series.rolling(window=window, min_periods=1).mean().reset_index(level=0, drop=True)
                )
                out[f"{sensor}_roll_std_{window}"] = (
                    series.rolling(window=window, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
                )

            out[f"{sensor}_slope_{self.slope_window}"] = (
                series.rolling(window=self.slope_window, min_periods=2)
                .apply(self._slope, raw=True)
                .reset_index(level=0, drop=True)
                .fillna(0.0)
            )

        return out

    def transform(self, df: pd.DataFrame, *, keep_target: bool = False) -> pd.DataFrame:
        out = df.copy().sort_values([self.unit_col, self.cycle_col]).reset_index(drop=True)
        out = self._apply_condition_normalization(out)
        out = self._add_lag_features(out)
        out = self._add_rolling_features(out)

        # Fill early-cycle NaNs generated by lagging/rolling.
        numeric_cols = [c for c in out.columns if c not in {self.unit_col, self.cycle_col}]
        grouped = out.groupby(self.unit_col, group_keys=False)
        for col in numeric_cols:
            out[col] = grouped[col].transform(lambda s: s.ffill().bfill().fillna(0.0))

        if not keep_target and self.target_col in out.columns:
            out = out.drop(columns=[self.target_col])
        return out

    def fit_transform_train(self, train_df: pd.DataFrame, rul_cap: int) -> pd.DataFrame:
        self.fit(train_df)
        out = self.transform(train_df, keep_target=False)
        raw_rul = train_df.groupby(self.unit_col)[self.cycle_col].transform("max") - train_df[self.cycle_col]
        out[self.target_col] = np.clip(raw_rul.to_numpy(dtype=float), 0.0, float(rul_cap))
        return out

    def transform_test_last_cycle(self, test_df: pd.DataFrame, test_rul: np.ndarray) -> pd.DataFrame:
        out = self.transform(test_df, keep_target=False)
        last_rows = (
            out.sort_values([self.unit_col, self.cycle_col])
            .groupby(self.unit_col, as_index=False)
            .tail(1)
            .sort_values(self.unit_col)
            .reset_index(drop=True)
        )
        last_rows[self.target_col] = np.asarray(test_rul, dtype=float)
        return last_rows

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        blocked = {self.unit_col, self.cycle_col, self.target_col}
        return [c for c in df.columns if c not in blocked]


def _group_split(
    df: pd.DataFrame,
    unit_col: str,
    random_state: int,
    val_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=random_state)
    idx_train, idx_val = next(splitter.split(df, groups=df[unit_col].values))
    return idx_train, idx_val


def train_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    test_rul: np.ndarray,
    *,
    dataset_id: str,
    op_cols: Sequence[str] = ("setting_1", "setting_2", "TRA"),
    sensor_cols: Sequence[str] | None = None,
    cap_candidates: Sequence[int] = (110, 120, 125, 130, 140),
    n_trials: int = 30,
    random_state: int = 42,
    val_ratio: float = 0.2,
    use_condition_norm: bool | None = None,
) -> tuple[LGBMRegressor, FeatureEngineer, dict]:
    """Train LightGBM for RUL prediction with NASA-aware objective and Optuna tuning.

    Parameters
    ----------
    train_df, test_df:
        Raw C-MAPSS dataframes containing the unit, cycle, op setting, and sensor columns.
        The training frame does not need a precomputed RUL column.
    test_rul:
        The provided per-engine test RUL values from the official C-MAPSS RUL file.
    """

    if use_condition_norm is None:
        use_condition_norm = True

    if dataset_id == "FD004":
        rolling_windows = (5, 10, 20)
        lag_steps = (1, 5, 10)
        slope_window = 10
        condition_round = 2
        condition_min_count = 5
        cap_candidates = tuple(sorted(set(cap_candidates).intersection({100, 110, 120, 125}))) or cap_candidates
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

    use_nasa_objective = False
    lgb_objective = "regression"

    fe = FeatureEngineer(
        unit_col="unit_number",
        cycle_col="time_in_cycles",
        target_col="RUL",
        op_cols=tuple(op_cols),
        sensor_cols=sensor_cols,
        rolling_windows=rolling_windows,
        lag_steps=lag_steps,
        slope_window=slope_window,
        normalize_by_condition=use_condition_norm,
        condition_round=condition_round,
        condition_min_count=condition_min_count,
        dataset_id=dataset_id,
    )

    train_feat_base = fe.fit_transform_train(train_df, rul_cap=max(cap_candidates))
    test_feat = fe.transform_test_last_cycle(test_df, test_rul)

    feature_cols = fe.feature_columns(train_feat_base)
    X = train_feat_base[feature_cols].copy()
    y_raw = train_feat_base["RUL"].to_numpy(dtype=float)
    groups = train_feat_base[fe.unit_col].to_numpy(dtype=int)
    X_test = test_feat[feature_cols].copy()
    y_test = test_feat["RUL"].to_numpy(dtype=float)

    def objective(trial: optuna.Trial) -> float:
        rul_cap = trial.suggest_categorical("rul_cap", list(cap_candidates))
        y = np.minimum(y_raw, float(rul_cap))

        params = {
            "objective": lgb_objective,
            "n_estimators": trial.suggest_int("n_estimators", 400, 2500),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "max_depth": trial.suggest_categorical("max_depth", [-1, 4, 6, 8, 10, 12]),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 120),
            "path_smooth": trial.suggest_float("path_smooth", 0.0, 20.0),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.7, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.7, 1.0),
            "bagging_freq": trial.suggest_int("bagging_freq", 1, 7),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 10.0, log=True),
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": -1,
        }

        cv = GroupKFold(n_splits=3)
        fold_scores: list[float] = []
        for tr_idx, va_idx in cv.split(X, y, groups):
            model = LGBMRegressor(**params)
            model.fit(
                X.iloc[tr_idx],
                y[tr_idx],
                eval_set=[(X.iloc[va_idx], y[va_idx])],
                eval_metric=nasa_eval_metric,
                callbacks=[early_stopping(75, verbose=False), log_evaluation(0)],
            )
            pred = model.predict(X.iloc[va_idx])
            fold_scores.append(nasa_score(y[va_idx], pred))
        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    best_params = dict(study.best_trial.params)
    best_cap = int(best_params.pop("rul_cap"))
    final_y = np.minimum(y_raw, float(best_cap))

    final_params = {
        "objective": lgb_objective,
        "n_estimators": int(best_params["n_estimators"]),
        "learning_rate": float(best_params["learning_rate"]),
        "num_leaves": int(best_params["num_leaves"]),
        "max_depth": int(best_params["max_depth"]),
        "min_data_in_leaf": int(best_params["min_data_in_leaf"]),
        "path_smooth": float(best_params["path_smooth"]),
        "feature_fraction": float(best_params["feature_fraction"]),
        "bagging_fraction": float(best_params["bagging_fraction"]),
        "bagging_freq": int(best_params["bagging_freq"]),
        "lambda_l1": float(best_params["lambda_l1"]),
        "lambda_l2": float(best_params["lambda_l2"]),
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
    }

    train_idx, val_idx = _group_split(train_feat_base, fe.unit_col, random_state=random_state, val_ratio=val_ratio)
    model = LGBMRegressor(**final_params)
    model.fit(
        X.iloc[train_idx],
        final_y[train_idx],
        eval_set=[(X.iloc[val_idx], final_y[val_idx])],
        eval_metric=nasa_eval_metric,
        callbacks=[early_stopping(100, verbose=False), log_evaluation(0)],
    )

    preds = model.predict(X_test)
    serializable_params = dict(final_params)
    serializable_params["objective"] = "nasa_asymmetric_objective" if use_nasa_objective else "regression"
    summary = {
        "dataset": dataset_id,
        "model": "lightgbm_improved",
        "best_rul_cap": best_cap,
        "best_params": serializable_params,
        "optuna_best_val_nasa": float(study.best_value),
        "test_nasa_score": nasa_score(y_test, preds),
        "test_pred_mean": float(np.mean(preds)),
    }

    return model, fe, summary