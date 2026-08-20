"""
Builds per-user "normal behavior" baselines from the event log, then
engineers per-event deviation features:

  - off_hours_flag: event occurs outside the user's typical logon/logoff window
  - new_target_flag: first time this user has contacted/visited/used this target
  - device_first_use_flag: user has never used a removable device before
  - daily_file_volume_zscore: how unusual today's file activity is vs history
  - daily_email_volume_zscore: same, for email volume
"""

import pandas as pd
import numpy as np


def build_user_baselines(log_df, baseline_cutoff_frac=0.7):
    """
    Baselines are computed only from the first `baseline_cutoff_frac` of
    each user's timeline, so later anomalous activity can't contaminate
    its own baseline.
    """
    baselines = {}
    for user, grp in log_df.groupby("user"):
        grp_sorted = grp.sort_values("timestamp")
        cutoff_idx = max(1, int(len(grp_sorted) * baseline_cutoff_frac))
        train_grp = grp_sorted.iloc[:cutoff_idx]

        logon_events = train_grp[train_grp["activity_type"].isin(["logon", "logoff"])]
        hours = logon_events["timestamp"].dt.hour
        normal_range = (int(hours.min()), int(hours.max())) if len(hours) else (8, 18)

        known_targets = set(train_grp["target"].unique())
        ever_used_device = bool((train_grp["activity_type"] == "device_connect").any())

        baselines[user] = {
            "normal_hour_range": normal_range,
            "known_targets": known_targets,
            "ever_used_device": ever_used_device,
        }
    return baselines


def engineer_features(log_df, baselines):
    df = log_df.copy().sort_values(["user", "timestamp"]).reset_index(drop=True)

    off_hours_flags = []
    new_target_flags = []
    device_first_use_flags = []

    seen_targets_per_user = {}
    device_used_per_user = {}

    for row in df.itertuples():
        user = row.user
        hour = row.timestamp.hour
        target = row.target
        activity = row.activity_type

        normal_range = baselines[user]["normal_hour_range"]
        off_hours = int(not (normal_range[0] - 1 <= hour <= normal_range[1] + 1))
        off_hours_flags.append(off_hours if activity in ("logon", "logoff") else 0)

        seen = seen_targets_per_user.setdefault(user, set())
        is_new = int(target not in seen and activity in ("email", "http", "logon", "logoff"))
        new_target_flags.append(is_new)
        seen.add(target)

        used_device_before = device_used_per_user.get(user, False)
        is_first_device_use = int(activity == "device_connect" and not used_device_before)
        device_first_use_flags.append(is_first_device_use)
        if activity == "device_connect":
            device_used_per_user[user] = True

    df["off_hours_flag"] = off_hours_flags
    df["new_target_flag"] = new_target_flags
    df["device_first_use_flag"] = device_first_use_flags

    df["date"] = df["timestamp"].dt.date
    for activity in ["file", "email"]:
        col_name = f"daily_{activity}_volume_zscore"
        daily_counts = (
            df[df["activity_type"] == activity]
            .groupby(["user", "date"])
            .size()
            .rename("count")
            .reset_index()
        )
        user_stats = daily_counts.groupby("user")["count"].agg(["mean", "std"]).reset_index()
        user_stats["std"] = user_stats["std"].replace(0, 1).fillna(1)
        daily_counts = daily_counts.merge(user_stats, on="user", how="left")
        daily_counts[col_name] = (daily_counts["count"] - daily_counts["mean"]) / daily_counts["std"]

        df = df.merge(
            daily_counts[["user", "date", col_name]],
            on=["user", "date"],
            how="left",
        )
        df[col_name] = df[col_name].fillna(0)

    return df


if __name__ == "__main__":
    from data_loader import generate_synthetic_cert_data

    log_df, roles_df, gt = generate_synthetic_cert_data()
    baselines = build_user_baselines(log_df)
    featured_df = engineer_features(log_df, baselines)
    print(featured_df[featured_df["off_hours_flag"] == 1].head())
    print("\nFeature columns added:", [c for c in featured_df.columns if "flag" in c or "zscore" in c])
