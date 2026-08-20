"""
Renders a per-user event timeline as a horizontal scatter plot:
x-axis = time, y-axis = user, point color = anomaly score.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_flagged_timeline(scored_df, ground_truth=None, min_score=0.3, out_path="timeline.png"):
    flagged = scored_df[scored_df["combined_score"] > min_score].copy()
    flagged = flagged.sort_values(["user", "timestamp"])

    users = sorted(flagged["user"].unique(), key=lambda u: (not (ground_truth or {}).get(u, False), u))
    user_y = {u: i for i, u in enumerate(users)}

    fig, ax = plt.subplots(figsize=(11, max(4, len(users) * 0.35)))

    colors = flagged["combined_score"]
    y_vals = flagged["user"].map(user_y)

    sc = ax.scatter(flagged["timestamp"], y_vals, c=colors, cmap="Reds", vmin=0, vmax=1, s=40, edgecolors="black", linewidths=0.3)

    ax.set_yticks(list(user_y.values()))
    labels = []
    for u in users:
        tag = " (true insider)" if ground_truth and ground_truth.get(u) else ""
        labels.append(f"{u}{tag}")
    ax.set_yticklabels(labels, fontsize=8)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()

    ax.set_xlabel("Time")
    ax.set_title("Flagged Event Timeline — Insider Threat Reconstruction")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Combined anomaly score")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved timeline plot to {out_path}")
    return out_path


if __name__ == "__main__":
    from data_loader import generate_synthetic_cert_data
    from baseline import build_user_baselines, engineer_features
    from anomaly_detection import compute_combined_scores

    log_df, roles_df, gt = generate_synthetic_cert_data()
    baselines = build_user_baselines(log_df)
    featured_df = engineer_features(log_df, baselines)
    scored_df = compute_combined_scores(featured_df)

    plot_flagged_timeline(scored_df, ground_truth=gt, out_path="timeline.png")
