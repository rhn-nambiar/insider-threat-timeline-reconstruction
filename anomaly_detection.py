"""
Hybrid anomaly scoring: rule-based layer + Isolation Forest, blended
into a weighted combined score.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "off_hours_flag",
    "new_target_flag",
    "device_first_use_flag",
    "daily_file_volume_zscore",
    "daily_email_volume_zscore",
]

# Rule-based layer weighted higher (0.6) since its triggers (e.g.
# first-ever device use) are high-precision signals grounded in
# documented CERT insider scenarios. Isolation Forest gets 0.4 - better
# at catching combinations of mild deviations, but noisier on a small
# synthetic sample.
RULE_WEIGHT = 0.6
ISOLATION_WEIGHT = 0.4
FLAG_THRESHOLD = 0.5


def apply_rule_based_layer(featured_df):
    df = featured_df.copy()

    rule_score = np.zeros(len(df))
    rule_score += df["device_first_use_flag"] * 1.0
    rule_score += ((df["off_hours_flag"] == 1) & (df["daily_file_volume_zscore"] > 1.5)).astype(int) * 1.0
    rule_score += ((df["new_target_flag"] == 1) & (df["activity_type"] == "email") & (df["off_hours_flag"] == 0)).astype(int) * 0.3

    df["rule_score"] = np.clip(rule_score, 0, 1)
    return df


def apply_isolation_forest_layer(featured_df, contamination=0.05, random_state=42):
    df = featured_df.copy()
    X = df[FEATURE_COLUMNS].fillna(0)

    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state)
    iso.fit(X)

    raw_scores = iso.decision_function(X)
    inverted = -raw_scores
    if inverted.max() > inverted.min():
        norm_scores = (inverted - inverted.min()) / (inverted.max() - inverted.min())
    else:
        norm_scores = np.zeros(len(inverted))

    df["isolation_score"] = norm_scores
    return df


def compute_combined_scores(featured_df):
    df = apply_rule_based_layer(featured_df)
    df = apply_isolation_forest_layer(df)

    df["combined_score"] = (RULE_WEIGHT * df["rule_score"]) + (ISOLATION_WEIGHT * df["isolation_score"])
    df["is_flagged"] = (df["combined_score"] > FLAG_THRESHOLD).astype(int)
    return df


def evaluate_against_ground_truth(scored_df, ground_truth):
    """
    Aggregates per-event flags to a per-user prediction, joined
    explicitly on `user` (not positional concatenation).
    """
    from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

    per_user_flag = scored_df.groupby("user")["is_flagged"].max().rename("predicted_insider")
    truth_series = pd.Series(ground_truth, name="true_insider").astype(int)

    merged = pd.concat([per_user_flag, truth_series], axis=1).fillna(0)
    merged["predicted_insider"] = merged["predicted_insider"].astype(int)
    merged["true_insider"] = merged["true_insider"].astype(int)

    y_true = merged["true_insider"]
    y_pred = merged["predicted_insider"]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    return metrics, merged


if __name__ == "__main__":
    from data_loader import generate_synthetic_cert_data
    from baseline import build_user_baselines, engineer_features

    log_df, roles_df, gt = generate_synthetic_cert_data()
    baselines = build_user_baselines(log_df)
    featured_df = engineer_features(log_df, baselines)
    scored_df = compute_combined_scores(featured_df)

    metrics, per_user = evaluate_against_ground_truth(scored_df, gt)
    print("Evaluation metrics:", metrics)
    print("\nPer-user predictions:\n", per_user)
