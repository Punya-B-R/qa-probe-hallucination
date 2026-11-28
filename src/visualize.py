"""Figures for hallucination detection / quantization analysis."""

from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

FEATURES = [
    "token_entropy",
    "max_token_prob",
    "prob_gap",
    "entropy_variance",
    "max_entropy_ratio",
]

GBDT_PARAMS = dict(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
)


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


def _load_halueval_merged(bit4_csv: str, bit8_csv: str) -> pd.DataFrame:
    df4 = pd.read_csv(bit4_csv)
    df8 = pd.read_csv(bit8_csv)
    df4 = df4[df4["source"].astype(str).str.lower() == "halueval"].reset_index(drop=True)
    df8 = df8[df8["source"].astype(str).str.lower() == "halueval"].reset_index(drop=True)
    merged = pd.merge(
        df4[FEATURES + ["question", "is_hallucinated"]],
        df8[FEATURES],
        on=None,
        left_index=True,
        right_index=True,
        suffixes=("_4bit", "_8bit"),
    )
    for f in FEATURES:
        merged[f + "_residual"] = merged[f + "_4bit"] - merged[f + "_8bit"]
    return merged


def fig1_motivation(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    merged = _load_halueval_merged(bit4_csv, bit8_csv)
    cols_8 = [f + "_8bit" for f in FEATURES]
    cols_4 = [f + "_4bit" for f in FEATURES]
    X8 = merged[cols_8].to_numpy(dtype=np.float64)
    X4 = merged[cols_4].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(X8).all(axis=1) & np.isfinite(X4).all(axis=1)
    X8, X4, y = X8[mask], X4[mask], y[mask]

    df_len = len(y)
    idx_train, idx_test = train_test_split(
        range(df_len),
        test_size=0.2,
        random_state=42,
    )
    idx_train = np.asarray(idx_train, dtype=int)
    idx_test = np.asarray(idx_test, dtype=int)
    y_train, y_test = y[idx_train], y[idx_test]

    # Experiment 1: 8-bit → 8-bit (train scaler on 8-bit train only)
    scaler8 = StandardScaler()
    X8_tr = scaler8.fit_transform(X8[idx_train])
    X8_te = scaler8.transform(X8[idx_test])
    clf_8 = GradientBoostingClassifier(**GBDT_PARAMS)
    clf_8.fit(X8_tr, y_train)
    auroc_8bit = float(roc_auc_score(y_test, clf_8.predict_proba(X8_te)[:, 1]))

    # Experiment 2: same clf_8, same scaler8 — evaluate on 4-bit test only
    X4_te_scaled = scaler8.transform(X4[idx_test])
    auroc_drop = float(roc_auc_score(y_test, clf_8.predict_proba(X4_te_scaled)[:, 1]))

    # Experiment 3: new scaler + new model on 4-bit train / test
    scaler4 = StandardScaler()
    X4_tr = scaler4.fit_transform(X4[idx_train])
    X4_te = scaler4.transform(X4[idx_test])
    clf_4 = GradientBoostingClassifier(**GBDT_PARAMS)
    clf_4.fit(X4_tr, y_train)
    auroc_4bit = float(roc_auc_score(y_test, clf_4.predict_proba(X4_te)[:, 1]))

    print(f"Fig1 AUROC 8-bit→8-bit (Full Prec.): {auroc_8bit:.4f}")
    print(f"Fig1 AUROC 8-bit→4-bit (Degraded): {auroc_drop:.4f}")
    print(f"Fig1 AUROC 4-bit→4-bit (Adapted): {auroc_4bit:.4f}")

    labels = [
        "8-bit→8-bit\n(Full Prec.)",
        "8-bit→4-bit\n(Degraded)",
        "4-bit→4-bit\n(Adapted)",
    ]
    vals = [auroc_8bit, auroc_drop, auroc_4bit]
    colors = ["#2ecc71", "#e74c3c", "#f39c12"]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.5, label="Random")
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Hallucination Detection Degrades Under Quantization")
    ax.legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig1_motivation.png"), dpi=150)
    plt.close(fig)


def fig2_signal_distributions(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    df4 = pd.read_csv(bit4_csv)
    df8 = pd.read_csv(bit8_csv)
    df4 = df4[df4["source"].astype(str).str.lower() == "halueval"].reset_index(drop=True)
    df8 = df8[df8["source"].astype(str).str.lower() == "halueval"].reset_index(drop=True)
    y = _labels_to_int(df4["is_hallucinated"])
    signals = ["token_entropy", "max_token_prob", "prob_gap"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, sig in zip(axes, signals):
        v8 = df8[sig].to_numpy(dtype=np.float64)
        v4 = df4[sig].to_numpy(dtype=np.float64)
        m = np.isfinite(v8) & np.isfinite(v4)
        v8, v4, y_ = v8[m], v4[m], y[m]
        h = y_.astype(bool)

        sns.kdeplot(
            v8[~h], ax=ax, color="#2980b9", linestyle="-", linewidth=2,
            fill=False, label="8-bit Correct",
        )
        sns.kdeplot(
            v8[h], ax=ax, color="#2980b9", linestyle="--", linewidth=2,
            fill=False, label="8-bit Hallucinated",
        )
        sns.kdeplot(
            v4[~h], ax=ax, color="#c0392b", linestyle="-", linewidth=2,
            fill=False, label="4-bit Correct",
        )
        sns.kdeplot(
            v4[h], ax=ax, color="#c0392b", linestyle="--", linewidth=2,
            fill=False, label="4-bit Hallucinated",
        )
        title = sig.replace("_", " ").title()
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        "Signal Distributions: 8-bit vs 4-bit Quantization",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig2_distributions.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig3_residual_pca(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    merged = _load_halueval_merged(bit4_csv, bit8_csv)
    resid_cols = [f + "_residual" for f in FEATURES]
    Xr = merged[resid_cols].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(Xr).all(axis=1)
    Xr, y = Xr[mask], y[mask]

    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(Xr)

    fig, ax = plt.subplots(figsize=(8, 6))
    nh = y == 0
    h = y == 1
    ax.scatter(Z[nh, 0], Z[nh, 1], c="#27ae60", alpha=0.6, s=30, label="Non-Hallucinated")
    ax.scatter(Z[h, 0], Z[h, 1], c="#e74c3c", alpha=0.6, s=30, label="Hallucinated")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA of Quantization Residual Features")
    ax.legend()
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig3_residual_pca.png"), dpi=150)
    plt.close(fig)


def fig4_main_results(output_dir: str) -> None:
    methods = [
        "Random",
        "Entropy Only",
        "Perplexity Only",
        "SelfCheckGPT-Proxy",
        "Baseline (4-bit)",
        "8-bit Full Prec.",
        "QA-Probe (Ours)",
    ]
    aurocs = [0.50, 0.7029, 0.7420, 0.8217, 0.8304, 0.8894, 0.8928]
    order = np.argsort(aurocs)
    methods_s = [methods[i] for i in order]
    aurocs_s = [aurocs[i] for i in order]
    colors = ["#e74c3c" if m == "QA-Probe (Ours)" else "#95a5a6" for m in methods_s]

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(methods_s))
    ax.barh(y_pos, aurocs_s, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1.5, label="Random")
    for i, v in enumerate(aurocs_s):
        ax.text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=10)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(methods_s)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("AUROC")
    ax.set_title("Hallucination Detection Performance Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig4_main_results.png"), dpi=150)
    plt.close(fig)


def fig5_ablation(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    merged = _load_halueval_merged(bit4_csv, bit8_csv)
    cols_4 = [f + "_4bit" for f in FEATURES]
    cols_8 = [f + "_8bit" for f in FEATURES]
    cols_r = [f + "_residual" for f in FEATURES]
    cols_10 = cols_4 + cols_r

    X4 = merged[cols_4].to_numpy(dtype=np.float64)
    X8 = merged[cols_8].to_numpy(dtype=np.float64)
    Xr = merged[cols_r].to_numpy(dtype=np.float64)
    X10 = merged[cols_10].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(X10).all(axis=1)
    X4, X8, Xr, X10, y = X4[mask], X8[mask], Xr[mask], X10[mask], y[mask]

    idx = np.arange(len(y), dtype=int)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=42
    )
    y_train, y_test = y[idx_train], y[idx_test]

    def _auroc(X: np.ndarray) -> float:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[idx_train])
        X_te = scaler.transform(X[idx_test])
        clf = GradientBoostingClassifier(**GBDT_PARAMS)
        clf.fit(X_tr, y_train)
        return float(roc_auc_score(y_test, clf.predict_proba(X_te)[:, 1]))

    labels = [
        "4-bit Only\n(5 features)",
        "8-bit Only\n(5 features)",
        "Residuals Only\n(5 features)",
        "QA-Probe\n(10 features)",
    ]
    vals = [
        _auroc(X4),
        _auroc(X8),
        _auroc(Xr),
        _auroc(X10),
    ]
    colors = ["#3498db", "#9b59b6", "#1abc9c", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Ablation: Contribution of Each Feature Set")
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig5_ablation.png"), dpi=150)
    plt.close(fig)


def fig6_feature_importance(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    merged = _load_halueval_merged(bit4_csv, bit8_csv)
    cols_4 = [f + "_4bit" for f in FEATURES]
    cols_r = [f + "_residual" for f in FEATURES]
    cols_10 = cols_4 + cols_r
    names = [
        "Entropy (4bit)",
        "Max Prob (4bit)",
        "Prob Gap (4bit)",
        "Entropy Var (4bit)",
        "Max Ent Pos (4bit)",
        "Entropy Resid",
        "Max Prob Resid",
        "Prob Gap Resid",
        "Entropy Var Resid",
        "Max Ent Pos Resid",
    ]
    X = merged[cols_10].to_numpy(dtype=np.float64)
    y = _labels_to_int(merged["is_hallucinated"])
    mask = np.isfinite(X).all(axis=1)
    X, y = X[mask], y[mask]

    idx = np.arange(len(y), dtype=int)
    idx_train, idx_test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=42
    )
    y_train = y[idx_train]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[idx_train])
    clf = GradientBoostingClassifier(**GBDT_PARAMS)
    clf.fit(X_tr, y_train)
    imp = clf.feature_importances_

    order = np.argsort(imp)
    names_s = [names[i] for i in order]
    imp_s = imp[order]
    colors = ["#e74c3c" if "Resid" in n else "#3498db" for n in names_s]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(names_s))
    ax.barh(y_pos, imp_s, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names_s)
    ax.set_xlabel("Importance Score")
    ax.set_title("Feature Importance in QA-Probe")
    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "fig6_feature_importance.png"), dpi=150)
    plt.close(fig)


def generate_all(bit4_csv: str, bit8_csv: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    fig1_motivation(bit4_csv, bit8_csv, output_dir)
    print("Generated: fig1_motivation.png")
    fig2_signal_distributions(bit4_csv, bit8_csv, output_dir)
    print("Generated: fig2_distributions.png")
    fig3_residual_pca(bit4_csv, bit8_csv, output_dir)
    print("Generated: fig3_residual_pca.png")
    fig4_main_results(output_dir)
    print("Generated: fig4_main_results.png")
    fig5_ablation(bit4_csv, bit8_csv, output_dir)
    print("Generated: fig5_ablation.png")
    fig6_feature_importance(bit4_csv, bit8_csv, output_dir)
    print("Generated: fig6_feature_importance.png")
    print(f"All figures saved to {output_dir}")


if __name__ == "__main__":
    generate_all(
        "outputs/signals/signals_4bit.csv",
        "outputs/signals/signals_8bit.csv",
        "outputs/figures/",
    )
