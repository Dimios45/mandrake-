"""
trial/utils.py — Shared utilities for all trial experiments.

Provides:
  - Data loading (handcrafted features, ESM-2 embeddings, sequences)
  - CLS metric computation (PR-AUC + Weighted Spearman)
  - Preprocessing (imputation, scaling)
  - LOFO split iterator
  - Results logging
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, auc, f1_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import os

# Base path relative to this file
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "..", "data")


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────

def load_data():
    """
    Load the full RT dataset.

    Returns
    -------
    X            : (57, 66) float array of handcrafted features
    y_active     : (57,) binary activity labels
    y_efficiency : (57,) PE efficiency in percent (0 for inactive)
    families     : (57,) string array of RT family names
    rt_names     : (57,) string array of RT identifiers
    feature_names: list of 66 feature column names
    """
    sequences = pd.read_csv(os.path.join(DATA_DIR, "rt_sequences.csv"))
    features_raw = pd.read_csv(os.path.join(DATA_DIR, "handcrafted_features.csv"))
    df = sequences.merge(features_raw, on="rt_name", how="left")

    # Normalise TRUE/FALSE string columns
    for col in features_raw.columns:
        if (features_raw[col].dtype == object
                and col not in {"rt_name", "rt_family", "yxdd_seq"}):
            features_raw[col] = pd.to_numeric(
                features_raw[col].map({"TRUE": 1, "FALSE": 0})
                                  .fillna(features_raw[col]),
                errors="coerce",
            )

    skip_cols = {"rt_name", "rt_family", "yxdd_seq"}
    feature_names = [c for c in features_raw.columns if c not in skip_cols]

    X = features_raw[feature_names].copy()
    for col in feature_names:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    X = X.values.astype(float)

    y_active     = df["active"].values.astype(int)
    y_efficiency = df["pe_efficiency_pct"].values.astype(float)
    families     = df["rt_family_x"].values
    rt_names     = df["rt_name"].values

    return X, y_active, y_efficiency, families, rt_names, feature_names


def load_esm2_embeddings():
    """
    Load pre-computed ESM-2 1280-dim embeddings.

    Returns
    -------
    names      : (57,) array of RT names
    embeddings : (57, 1280) float32 array
    """
    data = np.load(os.path.join(DATA_DIR, "esm2_embeddings.npz"), allow_pickle=True)
    return data["names"], data["embeddings"]


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_pr_auc(y_true, y_score):
    """Precision-Recall AUC (handles edge cases)."""
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return auc(recall, precision)


def compute_weighted_spearman(y_eff, y_score):
    """
    Weighted Spearman correlation.

    Weight per sample = pe_efficiency + epsilon (0.1).
    Inactive RTs (0 efficiency) get weight 0.1, so they barely affect the score.
    MMLV (41%) gets weight 41.1 — its rank matters enormously.

    Returns max(0, weighted_spearman) to floor at 0.
    """
    epsilon = 0.1
    weights = np.array(y_eff, dtype=float) + epsilon

    rank_true = pd.Series(y_eff).rank().values
    rank_pred = pd.Series(y_score).rank().values

    w_sum   = weights.sum()
    mean_rt = np.sum(weights * rank_true) / w_sum
    mean_rp = np.sum(weights * rank_pred) / w_sum
    cov     = np.sum(weights * (rank_true - mean_rt) * (rank_pred - mean_rp)) / w_sum
    std_rt  = np.sqrt(np.sum(weights * (rank_true - mean_rt) ** 2) / w_sum)
    std_rp  = np.sqrt(np.sum(weights * (rank_pred - mean_rp) ** 2) / w_sum)

    if std_rt < 1e-10 or std_rp < 1e-10:
        return 0.0
    return max(0.0, cov / (std_rt * std_rp))


def compute_cls(y_active, y_eff, y_score):
    """
    CLS = 2 × PR-AUC × WSpearman / (PR-AUC + WSpearman)

    Returns (cls, pr_auc, weighted_spearman).
    """
    pr = compute_pr_auc(y_active, y_score)
    ws = compute_weighted_spearman(y_eff, y_score)
    if np.isnan(pr) or pr + ws < 1e-10:
        return 0.0, pr, ws
    cls = 2 * pr * ws / (pr + ws)
    return cls, pr, ws


def best_f1_threshold(y_true, y_score):
    """Find threshold maximizing F1 on positive class."""
    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        preds = (y_score >= t).astype(int)
        if 0 < preds.sum() < len(preds):
            f = f1_score(y_true, preds)
            if f > best_f1:
                best_f1, best_t = f, t
    return best_t, best_f1


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(X_train, X_test, strategy="median"):
    """
    Impute then z-score normalise.

    Returns X_train_sc, X_test_sc, fitted imputer, fitted scaler.
    """
    imp = SimpleImputer(strategy=strategy)
    X_tr = imp.fit_transform(X_train)
    X_te = imp.transform(X_test)

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    return X_tr, X_te, imp, sc


# ─────────────────────────────────────────────
# CROSS-VALIDATION
# ─────────────────────────────────────────────

def lofo_splits(families):
    """
    Yield (family_name, train_mask, test_mask) for each family.
    """
    for fam in sorted(set(families)):
        test_mask  = families == fam
        train_mask = ~test_mask
        yield fam, train_mask, test_mask


# ─────────────────────────────────────────────
# RESULTS LOGGING
# ─────────────────────────────────────────────

def save_results(name, y_active, y_eff, y_score, rt_names, families,
                 results_dir=None, verbose=True):
    """
    Compute CLS, save submission CSV to results/, and print summary.

    Returns (cls, pr_auc, weighted_spearman).
    """
    if results_dir is None:
        results_dir = os.path.join(_HERE, "results")
    os.makedirs(results_dir, exist_ok=True)

    cls, pr, ws = compute_cls(y_active, y_eff, y_score)

    # Normalise scores to [0, 1]
    s_min, s_max = y_score.min(), y_score.max()
    scores_norm = (y_score - s_min) / (s_max - s_min + 1e-12)

    thresh, f1 = best_f1_threshold(y_active, scores_norm)
    binary = (scores_norm >= thresh).astype(int)

    df_out = pd.DataFrame({
        "rt_name":         rt_names,
        "family":          families,
        "true_active":     y_active,
        "pe_efficiency":   y_eff,
        "predicted_active": binary,
        "predicted_score": np.round(scores_norm, 6),
    })
    out_path = os.path.join(results_dir, f"{name}.csv")
    df_out.to_csv(out_path, index=False)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        print(f"  PR-AUC:            {pr:.4f}")
        print(f"  Weighted Spearman: {ws:.4f}")
        print(f"  CLS:               {cls:.4f}")
        print(f"  Threshold:         {thresh:.2f}  F1={f1:.4f}")
        print(f"  Pred active:       {binary.sum()}/{len(binary)}")
        print(f"  Saved to: {out_path}")

    return cls, pr, ws


def print_leaderboard(results):
    """Pretty-print a list of (name, cls, pr, ws) tuples sorted by CLS."""
    print(f"\n{'='*65}")
    print(f"{'LEADERBOARD':^65}")
    print(f"{'='*65}")
    print(f"  {'Method':<35} {'CLS':>7} {'PR-AUC':>7} {'WSpear':>7}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*7}")
    for name, cls, pr, ws in sorted(results, key=lambda x: -x[1]):
        print(f"  {name:<35} {cls:>7.4f} {pr:>7.4f} {ws:>7.4f}")
    print(f"{'='*65}")
