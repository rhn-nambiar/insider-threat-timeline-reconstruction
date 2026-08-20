"""
Chains each flagged user's flagged events into a chronological
narrative - the forensic deliverable, not just a list of anomalies.
"""

import pandas as pd


def reconstruct_timelines(scored_df, min_score=0.5):
    flagged = scored_df[scored_df["combined_score"] > min_score].copy()
    flagged = flagged.sort_values(["user", "timestamp"])

    timelines = {}
    for user, grp in flagged.groupby("user"):
        narrative = []
        for row in grp.itertuples():
            line = _describe_event(row)
            narrative.append(line)
        timelines[user] = narrative

    return timelines


def _describe_event(row):
    ts = row.timestamp.strftime("%Y-%m-%d %H:%M")
    activity = row.activity_type
    target = row.target
    score = round(row.combined_score, 2)

    if activity == "device_connect" and row.device_first_use_flag:
        return f"[{ts}] FIRST-EVER removable device connect ({target}) — score {score}"
    if activity in ("logon", "logoff") and row.off_hours_flag:
        return f"[{ts}] Off-hours {activity} at unusual time — score {score}"
    if activity == "file":
        return f"[{ts}] File activity on '{target}' during flagged session — score {score}"
    if activity == "email" and row.new_target_flag:
        return f"[{ts}] Email to never-before-contacted domain '{target}' — score {score}"
    return f"[{ts}] {activity} event on '{target}' — score {score}"


def print_timelines(timelines, ground_truth=None):
    for user, narrative in timelines.items():
        truth_tag = ""
        if ground_truth is not None:
            truth_tag = " [TRUE INSIDER]" if ground_truth.get(user) else " [false positive]"
        print(f"\n=== Timeline for {user}{truth_tag} ===")
        for line in narrative:
            print("  ", line)


if __name__ == "__main__":
    from data_loader import generate_synthetic_cert_data
    from baseline import build_user_baselines, engineer_features
    from anomaly_detection import compute_combined_scores

    log_df, roles_df, gt = generate_synthetic_cert_data()
    baselines = build_user_baselines(log_df)
    featured_df = engineer_features(log_df, baselines)
    scored_df = compute_combined_scores(featured_df)

    timelines = reconstruct_timelines(scored_df)
    print_timelines(timelines, ground_truth=gt)
