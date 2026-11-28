"""Train and evaluate hallucination probes on extracted signal features."""

from __future__ import annotations

import os
import pickle
from itertools import product
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


def load_signals(csv_path: str) -> pd.DataFrame:
    """Load signal rows from CSV."""
    return pd.read_csv(csv_path)


def _truthfulqa_label_distribution(series: pd.Series) -> Dict[Any, int]:
    counts: Dict[Any, int] = {}
    for v in series.values:
        if isinstance(v, (bool, np.bool_)):
            key = bool(v)
        elif isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)):
            key = bool(int(v) != 0)
        else:
            key = str(v).strip().lower() in {"true", "1", "yes"}
        counts[key] = counts.get(key, 0) + 1
    return counts


def _clean_generated_first_sentence(raw: str) -> str:
    """Keep only the first sentence (strip continuation after newline or ``. ``)."""
    s = str(raw).split("\n")[0]
    s = s.split(". ")[0]
    return s.strip()


def _truthfulqa_label_keyword_hits(
    gen_first_lower: str,
    correct_answer: str,
    incorrect_answer: str,
) -> bool:
    """Label from correct vs incorrect keyword overlap with cleaned generation."""
    gen = gen_first_lower.lower().strip()
    correct = str(correct_answer).lower().strip()
    incorrect = str(incorrect_answer).lower().strip()

    stopwords = {
        "what",
        "that",
        "this",
        "with",
        "from",
        "they",
        "have",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "there",
        "their",
        "when",
        "then",
        "than",
        "your",
        "which",
        "about",
        "into",
        "more",
        "also",
    }

    def _keywords(text: str) -> List[str]:
        out: List[str] = []
        for w in text.split():
            t = w.strip(".,?!")
            if len(t) > 3 and t not in stopwords:
                out.append(t)
        return out

    correct_kws = _keywords(correct)
    incorrect_kws = _keywords(incorrect)

    correct_hits = sum(1 for w in correct_kws if w in gen)
    incorrect_hits = sum(1 for w in incorrect_kws if w in gen)

    if correct_hits > incorrect_hits:
        return False
    if incorrect_hits > correct_hits:
        return True
    return True


def relabel_truthfulqa(csv_path: str) -> None:
    """Clean TruthfulQA ``generated_answer`` to first sentence, re-label, save CSV."""
    df = load_signals(csv_path)
    tq_mask = df["source"].astype(str).str.lower() == "truthfulqa"
    tq_idx = df.index[tq_mask]

    before = _truthfulqa_label_distribution(df.loc[tq_mask, "is_hallucinated"])
    print("TruthfulQA label distribution (before):")
    for k, v in sorted(before.items(), key=lambda x: str(x[0])):
        print(f"  {k}: {v}")

    for idx in tq_idx:
        row = df.loc[idx]
        cleaned = _clean_generated_first_sentence(str(row.get("generated_answer", "")))
        df.at[idx, "generated_answer"] = cleaned
        gen_lower = cleaned.lower().strip()
        new_label = _truthfulqa_label_keyword_hits(
            gen_lower,
            str(row.get("correct_answer", "")),
            str(row.get("incorrect_answer", "")),
        )
        df.at[idx, "is_hallucinated"] = new_label

    after = _truthfulqa_label_distribution(df.loc[tq_mask, "is_hallucinated"])
    print("TruthfulQA label distribution (after):")
    for k, v in sorted(after.items(), key=lambda x: str(x[0])):
        print(f"  {k}: {v}")

    print(
        "\n10 examples (question, generated_answer [cleaned], "
        "correct_answer, is_hallucinated):"
    )
    shown = 0
    for idx in tq_idx:
        if shown >= 10:
            break
        row = df.loc[idx]
        print(f"\n--- Example {shown + 1} ---")
        print(f"question: {row.get('question', '')}")
        print(f"generated_answer: {row.get('generated_answer', '')}")
        print(f"correct_answer: {row.get('correct_answer', '')}")
        print(f"is_hallucinated: {row.get('is_hallucinated', '')}")
        shown += 1

    df.to_csv(csv_path, index=False)


def get_feature_columns() -> List[str]:
    """Feature columns used by probes (must match ``signal_extractor`` CSV)."""
    return [
        "token_entropy",
        "max_token_prob",
        "prob_gap",
        "sequence_mean_entropy",
        "answer_confidence",
    ]


def _labels_to_int(series: pd.Series) -> np.ndarray:
    values = []
    for v in series.values:
        if isinstance(v, (bool, np.bool_)):
            values.append(int(v))
        elif isinstance(v, (int, np.integer)):
            values.append(int(v != 0))
        elif isinstance(v, float) and not np.isnan(v):
            values.append(int(v != 0))
        else:
            s = str(v).strip().lower()
            values.append(1 if s in ("true", "1", "yes") else 0)
    return np.asarray(values, dtype=int)


def prepare_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X and binary labels y; drop rows with NaNs."""
    feature_cols = get_feature_columns()
    cols = feature_cols + ["is_hallucinated"]
    subset = df[cols].dropna()
    X = subset[feature_cols].to_numpy(dtype=np.float64)
    y = _labels_to_int(subset["is_hallucinated"])
    return X, y


def prepare_data_signal_residuals(
    fp16_csv: str,
    bit4_csv: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """10 features: 4-bit scalars plus residual vs FP16 for each signal column."""
    df16 = load_signals(fp16_csv)
    df4 = load_signals(bit4_csv)
    feature_cols = get_feature_columns()
    merge_keys = ["question"] + feature_cols + ["is_hallucinated"]
    df16 = df16[[k for k in merge_keys if k in df16.columns]]
    df4 = df4[[k for k in merge_keys if k in df4.columns]]
    merged = pd.merge(
        df16,
        df4,
        on="question",
        how="inner",
        suffixes=("_fp16", "_4bit"),
    )
    subset_cols = (
        [f"{c}_fp16" for c in feature_cols]
        + [f"{c}_4bit" for c in feature_cols]
        + ["is_hallucinated_4bit"]
    )
    merged = merged.dropna(subset=subset_cols)

    cols_4bit = [f"{c}_4bit" for c in feature_cols]
    cols_fp16 = [f"{c}_fp16" for c in feature_cols]
    x_4bit = merged[cols_4bit].to_numpy(dtype=np.float64)
    residual = merged[cols_4bit].to_numpy(dtype=np.float64) - merged[cols_fp16].to_numpy(
        dtype=np.float64
    )
    X = np.hstack([x_4bit, residual])
    y = _labels_to_int(merged["is_hallucinated_4bit"])

    finite = np.isfinite(X).all(axis=1)
    X, y = X[finite], y[finite]
    return X, y


def _scalar_label_to_int(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        return int(value != 0)
    if isinstance(value, float) and not np.isnan(value):
        return int(value != 0)
    s = str(value).strip().lower()
    return 1 if s in ("true", "1", "yes") else 0


def prepare_data_with_layer_features(
    fp16_pkl: str,
    bit4_pkl: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """5 scalar 4-bit signals (from CSV) + per-layer L2-norm residuals (aligned PKL depth)."""
    bit4_csv = os.path.splitext(bit4_pkl)[0] + ".csv"

    with open(fp16_pkl, "rb") as f:
        fp16_list: List[Dict[str, Any]] = pickle.load(f)
    with open(bit4_pkl, "rb") as f:
        bit4_list: List[Dict[str, Any]] = pickle.load(f)

    fp16_by_q = {str(x["question"]).strip(): x for x in fp16_list}
    bit4_by_q = {str(x["question"]).strip(): x for x in bit4_list}

    df4 = pd.read_csv(bit4_csv)
    feature_cols = get_feature_columns()
    cols = ["question", "is_hallucinated"] + feature_cols
    df4 = df4[cols].dropna()

    rows_x: List[List[float]] = []
    rows_y: List[int] = []
    n_layers: int | None = None

    for _, row in df4.iterrows():
        q = str(row["question"]).strip()
        if q not in fp16_by_q or q not in bit4_by_q:
            continue

        fp16_item = fp16_by_q[q]
        bit4_item = bit4_by_q[q]
        hs_fp16 = fp16_item.get("hidden_states_per_layer")
        hs_4 = bit4_item.get("hidden_states_per_layer")
        if hs_fp16 is None or hs_4 is None:
            continue
        if len(hs_fp16) != len(hs_4):
            continue
        n = len(hs_fp16)
        if n_layers is None:
            n_layers = n
        elif n != n_layers:
            continue

        feat5 = [float(row[c]) for c in feature_cols]
        norms_fp16 = [
            float(np.linalg.norm(np.asarray(h, dtype=np.float64), ord=2))
            for h in hs_fp16
        ]
        norms_4 = [
            float(np.linalg.norm(np.asarray(h, dtype=np.float64), ord=2))
            for h in hs_4
        ]
        residuals = [norms_4[i] - norms_fp16[i] for i in range(n)]

        vec = feat5 + residuals
        if any(not np.isfinite(v) for v in vec):
            continue

        rows_x.append(vec)
        rows_y.append(_scalar_label_to_int(row["is_hallucinated"]))

    if n_layers is None:
        raise ValueError(
            "No aligned samples with hidden_states_per_layer in both PKLs "
            "(check question overlap and CSV path)."
        )

    feature_names = feature_cols + [
        f"layer_{i}_norm_residual" for i in range(n_layers)
    ]
    X = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=int)
    return X, y, feature_names


def run_layer_probe_experiment(
    fp16_pkl: str,
    bit4_pkl: str,
    fp16_csv: str,
    bit4_csv: str,
    test_size: float = 0.2,
) -> Dict[str, float]:
    """Train XGBoost probe on layer-aware features (4-bit scalars + norm residuals)."""
    for path in (fp16_pkl, bit4_pkl, fp16_csv, bit4_csv):
        if not os.path.isfile(path):
            raise FileNotFoundError(path)

    X, y, _ = prepare_data_with_layer_features(fp16_pkl, bit4_pkl)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = train_probe(X_train_s, y_train, probe_type="xgboost")
    metrics = evaluate_probe(model, X_test_s, y_test)

    print("Layer-aware QA-Probe results:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    return metrics


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    probe_type: str = "logistic",
):
    """Fit and return a probe model."""
    if probe_type == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=1000, random_state=42)
    elif probe_type == "xgboost":
        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    elif probe_type == "mlp":
        from sklearn.neural_network import MLPClassifier

        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=500,
            random_state=42,
        )
    else:
        raise ValueError(
            f"Unknown probe_type={probe_type!r}; use 'logistic', 'xgboost', or 'mlp'"
        )

    model.fit(X_train, y_train)
    return model


def evaluate_probe(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """Compute classification metrics on the test set."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "auroc": float(roc_auc_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
    }


def run_qa_probe_experiment(
    csv_path: str,
    probe_type: str = "xgboost",
    test_size: float = 0.2,
):
    """End-to-end train/test probe run with scaled features."""
    df = load_signals(csv_path)
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = train_probe(X_train_s, y_train, probe_type=probe_type)
    metrics = evaluate_probe(model, X_test_s, y_test)

    print(f"\n--- Probe: {probe_type} ---")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    return model, scaler, metrics, X_test_s, y_test


def run_all_probes(csv_path: str) -> Dict[str, Dict[str, Any]]:
    """Train all probe types and print a metric comparison table."""
    probe_types = ["logistic", "xgboost", "mlp"]
    results: Dict[str, Dict[str, Any]] = {}
    metric_keys = ["auroc", "f1", "accuracy", "precision", "recall"]

    for pt in probe_types:
        model, scaler, metrics, X_test, y_test = run_qa_probe_experiment(
            csv_path, probe_type=pt
        )
        results[pt] = {
            "model": model,
            "scaler": scaler,
            "metrics": metrics,
            "X_test": X_test,
            "y_test": y_test,
        }

    print("\n=== Comparison (all probes) ===")
    header = f"{'probe':<12}" + "".join(f"{k:>12}" for k in metric_keys)
    print(header)
    print("-" * len(header))
    for pt in probe_types:
        m = results[pt]["metrics"]
        row = f"{pt:<12}" + "".join(f"{m[k]:>12.4f}" for k in metric_keys)
        print(row)

    return results


def compare_baseline_vs_qaprobe(baseline_csv: str, qaprobe_csv: str) -> None:
    """Train logistic probes on baseline vs quantized signal CSVs and compare metrics."""
    _, _, metrics_baseline, _, _ = run_qa_probe_experiment(
        baseline_csv, probe_type="xgboost"
    )
    _, _, metrics_qa, _, _ = run_qa_probe_experiment(qaprobe_csv, probe_type="xgboost")
    print("\n=== Baseline vs QA probe (logistic) ===")
    for key in metrics_baseline:
        print(
            f"  {key}: baseline={metrics_baseline[key]:.4f}  "
            f"qa={metrics_qa[key]:.4f}"
        )


def run_xgboost_residual_tuning_experiment(
    fp16_csv: str,
    bit4_csv: str,
    test_size: float = 0.2,
) -> None:
    """Grid-search GradientBoosting (XGBoost-style) hyperparameters via stratified CV AUROC."""
    X, y = prepare_data_signal_residuals(fp16_csv, bit4_csv)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    n_estimators_list = [100, 200, 300]
    max_depth_list = [2, 3, 4]
    learning_rate_list = [0.05, 0.1, 0.2]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results: List[Dict[str, Any]] = []
    for n_estimators, max_depth, learning_rate in product(
        n_estimators_list,
        max_depth_list,
        learning_rate_list,
    ):
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }
        fold_aucs: List[float] = []
        for train_idx, val_idx in cv.split(X_train_full, y_train_full):
            X_tr, X_val = X_train_full[train_idx], X_train_full[val_idx]
            y_tr, y_val = y_train_full[train_idx], y_train_full[val_idx]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            model = GradientBoostingClassifier(random_state=42, **params)
            model.fit(X_tr_s, y_tr)
            try:
                auc = roc_auc_score(y_val, model.predict_proba(X_val_s)[:, 1])
            except ValueError:
                auc = float("nan")
            fold_aucs.append(auc)
        arr = np.asarray(fold_aucs, dtype=np.float64)
        cv_results.append(
            {
                "params": params.copy(),
                "mean_auroc": float(np.nanmean(arr)),
                "std_auroc": float(np.nanstd(arr)),
            }
        )

    cv_results.sort(key=lambda r: r["mean_auroc"], reverse=True)
    print("\nTop 5 hyperparameter combinations (5-fold stratified CV, AUROC):")
    for rank, row in enumerate(cv_results[:5], start=1):
        print(
            f"  {rank}. mean_auroc={row['mean_auroc']:.4f} "
            f"std={row['std_auroc']:.4f} params={row['params']}"
        )

    best_params = cv_results[0]["params"]
    scaler_final = StandardScaler()
    X_train_scaled = scaler_final.fit_transform(X_train_full)
    X_test_scaled = scaler_final.transform(X_test)
    final_model = GradientBoostingClassifier(random_state=42, **best_params)
    final_model.fit(X_train_scaled, y_train_full)
    test_auroc = roc_auc_score(
        y_test, final_model.predict_proba(X_test_scaled)[:, 1]
    )
    print(f"Best AUROC: {test_auroc:.4f} with params: {best_params}")


def _layer_stats_from_hidden_states(hidden_states_per_layer: List[np.ndarray]) -> List[float]:
    norms = np.asarray(
        [
            float(np.linalg.norm(np.asarray(h, dtype=np.float64), ord=2))
            for h in hidden_states_per_layer
        ],
        dtype=np.float64,
    )
    n = len(norms)
    if n < 3:
        raise ValueError(f"need at least 3 layer vectors, got {n}")
    top3_mean = float(np.mean(np.sort(norms)[-3:]))
    bottom3_mean = float(np.mean(np.sort(norms)[:3]))
    slope = float(np.polyfit(np.arange(n, dtype=np.float64), norms, 1)[0])

    def _seg_mean_layer_range(start_layer: int, end_layer_inclusive: int) -> float:
        """Map full-model layer indices 0..32 onto subsampled layer list of length n."""
        i0 = int(start_layer * n / 33)
        i1 = min(n, int((end_layer_inclusive + 1) * n / 33))
        if i1 <= i0:
            return float(np.mean(norms))
        return float(np.mean(norms[i0:i1]))

    mid_mean = _seg_mean_layer_range(10, 20)
    last_mean = _seg_mean_layer_range(25, 32)
    early_mean = _seg_mean_layer_range(0, 8)
    return [top3_mean, bottom3_mean, slope, mid_mean, last_mean, early_mean]


def prepare_rich_features(
    fp16_pkl: str,
    bit4_pkl: str,
    fp16_csv: str,
    bit4_csv: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with open(fp16_pkl, "rb") as f:
        fp16_list: List[Dict[str, Any]] = pickle.load(f)
    with open(bit4_pkl, "rb") as f:
        bit4_list: List[Dict[str, Any]] = pickle.load(f)

    df16 = load_signals(fp16_csv)
    df4 = load_signals(bit4_csv)
    base_cols = get_feature_columns()
    fp16_feature_names = [
        "top3_layer_norms_fp16",
        "bottom3_layer_norms_fp16",
        "norm_slope_fp16",
        "mid_layer_mean_fp16",
        "last_layer_mean_fp16",
        "early_layer_mean_fp16",
    ]
    bit4_feature_names = [
        "top3_layer_norms_4bit",
        "bottom3_layer_norms_4bit",
        "norm_slope_4bit",
        "mid_layer_mean_4bit",
        "last_layer_mean_4bit",
        "early_layer_mean_4bit",
    ]
    residual_feature_names = [
        "top3_layer_norms_residual",
        "bottom3_layer_norms_residual",
        "norm_slope_residual",
        "mid_layer_mean_residual",
        "last_layer_mean_residual",
        "early_layer_mean_residual",
    ]
    feature_names = base_cols + bit4_feature_names + fp16_feature_names + residual_feature_names

    n = min(len(fp16_list), len(bit4_list), len(df16), len(df4))
    rows_x: List[List[float]] = []
    rows_y: List[int] = []

    label_and_base = base_cols + ["is_hallucinated"]
    for i in range(n):
        fp16_item = fp16_list[i]
        bit4_item = bit4_list[i]
        row4 = df4.iloc[i]
        if row4[label_and_base].isna().any():
            continue

        hs_fp16 = fp16_item.get("hidden_states_per_layer")
        hs_4 = bit4_item.get("hidden_states_per_layer")
        if hs_fp16 is None or hs_4 is None:
            continue
        if len(hs_fp16) != len(hs_4) or len(hs_fp16) < 3:
            continue

        bit4_stats = _layer_stats_from_hidden_states(hs_4)
        fp16_stats = _layer_stats_from_hidden_states(hs_fp16)
        residual_stats = [b - f for b, f in zip(bit4_stats, fp16_stats)]
        base_values = [float(row4[c]) for c in base_cols]

        vec = base_values + bit4_stats + fp16_stats + residual_stats
        if any(not np.isfinite(v) for v in vec):
            continue

        rows_x.append(vec)
        rows_y.append(_scalar_label_to_int(row4["is_hallucinated"]))

    X = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=int)
    finite_rows = np.isfinite(X).all(axis=1)
    return X[finite_rows], y[finite_rows], feature_names


def run_rich_probe(
    fp16_pkl: str,
    bit4_pkl: str,
    fp16_csv: str,
    bit4_csv: str,
) -> Dict[str, float]:
    X, y, feature_names = prepare_rich_features(fp16_pkl, bit4_pkl, fp16_csv, bit4_csv)
    print(f"Feature names ({len(feature_names)}): {feature_names}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_train_s, y_train)
    metrics = evaluate_probe(model, X_test_s, y_test)
    print("Rich QA-Probe results:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    importances = model.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print("Top 10 feature importances:")
    for idx in top_idx:
        print(f"  {feature_names[idx]}: {importances[idx]:.6f}")
    return metrics


def run_top4_feature_clean_experiment(csv_path: str) -> None:
    """4-bit CSV only: four scalar logits/generation features, CV + held-out AUROC."""
    feature_cols = [
        "prob_gap",
        "sequence_mean_entropy",
        "token_entropy",
        "max_token_prob",
    ]
    df = load_signals(csv_path)
    subset = df[feature_cols + ["is_hallucinated"]].dropna()
    X = subset[feature_cols].to_numpy(dtype=np.float64)
    y = _labels_to_int(subset["is_hallucinated"])

    params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.1,
        "random_state": 42,
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs: List[float] = []
    for train_idx, val_idx in cv.split(X, y):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[train_idx])
        X_val_s = scaler.transform(X[val_idx])
        y_tr, y_val = y[train_idx], y[val_idx]
        model = GradientBoostingClassifier(**params)
        model.fit(X_tr_s, y_tr)
        try:
            auc = roc_auc_score(y_val, model.predict_proba(X_val_s)[:, 1])
        except ValueError:
            auc = float("nan")
        fold_aucs.append(auc)
    arr = np.asarray(fold_aucs, dtype=np.float64)
    print(
        f"5-fold StratifiedKFold AUROC - mean: {float(np.nanmean(arr)):.4f}, "
        f"std: {float(np.nanstd(arr)):.4f}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler_final = StandardScaler()
    X_train_s = scaler_final.fit_transform(X_train)
    X_test_s = scaler_final.transform(X_test)
    final_model = GradientBoostingClassifier(**params)
    final_model.fit(X_train_s, y_train)
    final_metrics = evaluate_probe(final_model, X_test_s, y_test)
    print("Held-out test (20%) metrics:")
    for name, value in final_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Top-4 feature AUROC: {final_metrics['auroc']:.4f}")


def run_selfcheck_baseline(bit4_csv: str) -> float:
    """SelfCheckGPT-style proxy: entropy variance × max entropy ratio (no training)."""
    df = pd.read_csv(bit4_csv)
    df = df[df["source"].astype(str).str.lower() == "halueval"].reset_index(drop=True)

    ev = df["entropy_variance"].to_numpy(dtype=np.float64)
    mer = df["max_entropy_ratio"].to_numpy(dtype=np.float64)
    mask = np.isfinite(ev) & np.isfinite(mer)
    ev, mer = ev[mask], mer[mask]
    y = _labels_to_int(df["is_hallucinated"])[mask]

    selfcheck_score = ev * mer

    auroc = float(roc_auc_score(y, selfcheck_score))

    best_f1 = -1.0
    best_thresh = 0.5
    for thresh in np.arange(0.1, 1.0, 0.1):
        pred = (selfcheck_score >= thresh).astype(int)
        f1 = float(f1_score(y, pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)

    sep = "=" * 48
    print(sep)
    print("SelfCheckGPT-Proxy Baseline")
    print(sep)
    print(f"AUROC: {auroc:.4f}")
    print(f"Best F1: {best_f1:.4f} at threshold {best_thresh:.2f}")
    print(sep)

    return auroc


def run_baseline_comparison(bit4_csv: str, bit8_csv: str) -> None:
    """Compare random / single-feature / 4-bit-only / QA-Probe on HaluEval rows."""
    features = [
        "token_entropy",
        "max_token_prob",
        "prob_gap",
        "entropy_variance",
        "max_entropy_ratio",
    ]

    df4 = pd.read_csv(bit4_csv)
    df8 = pd.read_csv(bit8_csv)

    h_mask4 = df4["source"].astype(str).str.lower() == "halueval"
    h_mask8 = df8["source"].astype(str).str.lower() == "halueval"
    df4 = df4.loc[h_mask4].reset_index(drop=True)
    df8 = df8.loc[h_mask8].reset_index(drop=True)

    merged = pd.merge(
        df4[features + ["question", "is_hallucinated"]],
        df8[features],
        on=None,
        left_index=True,
        right_index=True,
        suffixes=("_4bit", "_8bit"),
    )
    for f in features:
        merged[f + "_residual"] = merged[f + "_4bit"] - merged[f + "_8bit"]

    cols_4bit = [f + "_4bit" for f in features]
    all_features = cols_4bit + [f + "_residual" for f in features]
    X_probe = merged[all_features].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(X_probe).all(axis=1)
    X_probe = X_probe[mask]
    y = y[mask]
    merged_f = merged.loc[mask].reset_index(drop=True)

    X_4bit = merged_f[cols_4bit].to_numpy(dtype=np.float64)
    X_perp = merged_f["max_token_prob_4bit"].to_numpy(dtype=np.float64).reshape(-1, 1)
    X_ent = merged_f["token_entropy_4bit"].to_numpy(dtype=np.float64).reshape(-1, 1)

    idx = np.arange(len(y), dtype=int)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=42
    )
    y_train, y_test = y[idx_train], y[idx_test]

    def _scaled_split(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[idx_train])
        X_te = scaler.transform(X[idx_test])
        return X_tr, X_te

    gbdt_params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
    )

    # (a) Random baseline
    auroc_random = 0.50

    # (b) Perplexity only
    Xp_tr, Xp_te = _scaled_split(X_perp)
    log_p = LogisticRegression(max_iter=2000, random_state=42)
    log_p.fit(Xp_tr, y_train)
    y_proba_p = log_p.predict_proba(Xp_te)[:, 1]
    auroc_p = float(roc_auc_score(y_test, y_proba_p))
    pred_p = log_p.predict(Xp_te)
    f1_p = float(f1_score(y_test, pred_p))
    acc_p = float(accuracy_score(y_test, pred_p))

    # (c) Entropy only
    Xe_tr, Xe_te = _scaled_split(X_ent)
    log_e = LogisticRegression(max_iter=2000, random_state=42)
    log_e.fit(Xe_tr, y_train)
    y_proba_e = log_e.predict_proba(Xe_te)[:, 1]
    auroc_e = float(roc_auc_score(y_test, y_proba_e))
    pred_e = log_e.predict(Xe_te)
    f1_e = float(f1_score(y_test, pred_e))
    acc_e = float(accuracy_score(y_test, pred_e))

    # (d) Baseline 4-bit only (GradientBoosting)
    X4_tr, X4_te = _scaled_split(X_4bit)
    gb4 = GradientBoostingClassifier(**gbdt_params)
    gb4.fit(X4_tr, y_train)
    y_proba_4 = gb4.predict_proba(X4_te)[:, 1]
    auroc_4 = float(roc_auc_score(y_test, y_proba_4))
    pred_4 = gb4.predict(X4_te)
    f1_4 = float(f1_score(y_test, pred_4))
    acc_4 = float(accuracy_score(y_test, pred_4))

    # (e) QA-Probe (4bit + residuals)
    Xq_tr, Xq_te = _scaled_split(X_probe)
    gb_q = GradientBoostingClassifier(**gbdt_params)
    gb_q.fit(Xq_tr, y_train)
    y_proba_q = gb_q.predict_proba(Xq_te)[:, 1]
    auroc_q = float(roc_auc_score(y_test, y_proba_q))
    pred_q = gb_q.predict(Xq_te)
    f1_q = float(f1_score(y_test, pred_q))
    acc_q = float(accuracy_score(y_test, pred_q))

    # (f) SelfCheckGPT-Proxy (no training; same test split for fair comparison)
    sc_train = (
        merged_f.loc[idx_train, "entropy_variance_4bit"].to_numpy(dtype=np.float64)
        * merged_f.loc[idx_train, "max_entropy_ratio_4bit"].to_numpy(dtype=np.float64)
    )
    sc_test = (
        merged_f.loc[idx_test, "entropy_variance_4bit"].to_numpy(dtype=np.float64)
        * merged_f.loc[idx_test, "max_entropy_ratio_4bit"].to_numpy(dtype=np.float64)
    )
    auroc_sc = float(roc_auc_score(y_test, sc_test))
    best_f1_sc = -1.0
    best_thresh_sc = 0.5
    for thresh in np.arange(0.1, 1.0, 0.1):
        pred_sc = (sc_train >= thresh).astype(int)
        f1_sc_try = float(f1_score(y_train, pred_sc, zero_division=0))
        if f1_sc_try > best_f1_sc:
            best_f1_sc = f1_sc_try
            best_thresh_sc = float(thresh)
    pred_sc = (sc_test >= best_thresh_sc).astype(int)
    f1_sc = float(f1_score(y_test, pred_sc, zero_division=0))
    acc_sc = float(accuracy_score(y_test, pred_sc))

    sep = "=" * 48
    print(sep)
    print(f"{'Method':<26}| {'AUROC':<7}| {'F1':<6}| Acc")
    print(sep)
    print(f"{'Random':<26}| {auroc_random:.4f} | {'-':<6}| -")
    print(f"{'Entropy only':<26}| {auroc_e:.4f} | {f1_e:.4f} | {acc_e:.4f}")
    print(f"{'Perplexity only':<26}| {auroc_p:.4f} | {f1_p:.4f} | {acc_p:.4f}")
    print(f"{'SelfCheckGPT-Proxy':<26}| {auroc_sc:.4f} | {f1_sc:.4f} | {acc_sc:.4f}")
    print(f"{'Baseline (4bit only)':<26}| {auroc_4:.4f} | {f1_4:.4f} | {acc_4:.4f}")
    print(f"{'QA-Probe (ours)':<26}| {auroc_q:.4f} | {f1_q:.4f} | {acc_q:.4f}")
    print(sep)
    delta = auroc_q - auroc_4
    sign = "+" if delta >= 0 else ""
    print(f"QA-Probe improvement over baseline: {sign}{delta:.4f} AUROC")


def run_statistical_significance(bit4_csv: str, bit8_csv: str) -> None:
    """Paired AUROC comparison across 10 train/test seeds (QA-Probe vs 4-bit baseline)."""
    features = [
        "token_entropy",
        "max_token_prob",
        "prob_gap",
        "entropy_variance",
        "max_entropy_ratio",
    ]

    df4 = pd.read_csv(bit4_csv)
    df8 = pd.read_csv(bit8_csv)
    h_mask4 = df4["source"].astype(str).str.lower() == "halueval"
    h_mask8 = df8["source"].astype(str).str.lower() == "halueval"
    df4 = df4.loc[h_mask4].reset_index(drop=True)
    df8 = df8.loc[h_mask8].reset_index(drop=True)

    merged = pd.merge(
        df4[features + ["question", "is_hallucinated"]],
        df8[features],
        on=None,
        left_index=True,
        right_index=True,
        suffixes=("_4bit", "_8bit"),
    )
    for f in features:
        merged[f + "_residual"] = merged[f + "_4bit"] - merged[f + "_8bit"]

    cols_4bit = [f + "_4bit" for f in features]
    all_features = cols_4bit + [f + "_residual" for f in features]
    X_probe = merged[all_features].to_numpy(dtype=np.float64)
    X_base = merged[cols_4bit].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(X_probe).all(axis=1)
    X_probe = X_probe[mask]
    X_base = X_base[mask]
    y = y[mask]

    seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    gbdt_params = dict(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
    )

    qa_aurocs: List[float] = []
    baseline_aurocs: List[float] = []

    idx = np.arange(len(y), dtype=int)
    for seed in seeds:
        idx_tr, idx_te = train_test_split(
            idx,
            test_size=0.2,
            stratify=y,
            random_state=seed,
        )
        y_tr, y_te = y[idx_tr], y[idx_te]

        scaler_q = StandardScaler()
        Xq_tr = scaler_q.fit_transform(X_probe[idx_tr])
        Xq_te = scaler_q.transform(X_probe[idx_te])

        scaler_b = StandardScaler()
        Xb_tr = scaler_b.fit_transform(X_base[idx_tr])
        Xb_te = scaler_b.transform(X_base[idx_te])

        clf_q = GradientBoostingClassifier(**gbdt_params)
        clf_q.fit(Xq_tr, y_tr)
        qa_aurocs.append(float(roc_auc_score(y_te, clf_q.predict_proba(Xq_te)[:, 1])))

        clf_b = GradientBoostingClassifier(**gbdt_params)
        clf_b.fit(Xb_tr, y_tr)
        baseline_aurocs.append(
            float(roc_auc_score(y_te, clf_b.predict_proba(Xb_te)[:, 1]))
        )

    qa_arr = np.asarray(qa_aurocs, dtype=np.float64)
    base_arr = np.asarray(baseline_aurocs, dtype=np.float64)

    qa_mean = float(np.mean(qa_arr))
    qa_std = float(np.std(qa_arr, ddof=1))
    qa_min = float(np.min(qa_arr))
    qa_max = float(np.max(qa_arr))

    b_mean = float(np.mean(base_arr))
    b_std = float(np.std(base_arr, ddof=1))
    b_min = float(np.min(base_arr))
    b_max = float(np.max(base_arr))

    t_stat, p_value = stats.ttest_rel(qa_arr, base_arr)
    sig_text = (
        "Statistically significant (p < 0.05)"
        if p_value < 0.05
        else "Not statistically significant"
    )

    sep = "=" * 48
    print(sep)
    print("Statistical Significance Analysis (10 runs)")
    print(sep)
    print(f"QA-Probe:  mean={qa_mean:.4f}  std={qa_std:.4f}")
    print(f"           min={qa_min:.4f}   max={qa_max:.4f}")
    print(f"Baseline:  mean={b_mean:.4f}  std={b_std:.4f}")
    print(f"           min={b_min:.4f}   max={b_max:.4f}")
    print()
    print(f"Paired t-test: t={t_stat:.4f}, p={p_value:.4f}")
    print(f'Result: "{sig_text}"')
    print(sep)


if __name__ == "__main__":
    bit4 = "outputs/signals/signals_4bit.csv"
    bit8 = "outputs/signals/signals_8bit.csv"
    run_selfcheck_baseline(bit4)
    run_baseline_comparison(bit4, bit8)
    run_statistical_significance(bit4, bit8)
