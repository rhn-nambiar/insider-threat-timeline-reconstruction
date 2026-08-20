"""
Runs the full insider-threat timeline reconstruction pipeline end-to-end.

Usage:
    python main.py                  # runs on synthetic demo data
    python main.py --real-data DIR  # runs on real CERT r4.2 CSVs in DIR
"""

import argparse

from data_loader import generate_synthetic_cert_data, load_real_cert_data
from baseline import build_user_baselines, engineer_features
from anomaly_detection import compute_combined_scores, evaluate_against_ground_truth
from timeline_reconstruction import reconstruct_timelines, print_timelines
from visualize import plot_flagged_timeline


def run_pipeline(log_df, ground_truth=None, out_dir="."):
    print(f"Loaded {len(log_df)} events across {log_df['user'].nunique()} users.\n")

    print("Building per-user baselines...")
    baselines = build_user_baselines(log_df)

    print("Engineering deviation features...")
    featured_df = engineer_features(log_df, baselines)

    print("Scoring events (rule-based + Isolation Forest hybrid)...")
    scored_df = compute_combined_scores(featured_df)

    if ground_truth is not None:
        metrics, per_user = evaluate_against_ground_truth(scored_df, ground_truth)
        print("\n=== Evaluation against ground truth ===")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}")

    print("\nReconstructing forensic timelines for flagged users...")
    timelines = reconstruct_timelines(scored_df)
    print_timelines(timelines, ground_truth=ground_truth)

    out_path = f"{out_dir}/timeline.png"
    plot_flagged_timeline(scored_df, ground_truth=ground_truth, out_path=out_path)

    return scored_df, timelines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-data", type=str, default=None,
                        help="Path to a directory containing real CERT r4.2 CSVs. "
                             "If omitted, runs on synthetic demo data instead.")
    parser.add_argument("--out-dir", type=str, default=".")
    args = parser.parse_args()

    if args.real_data:
        log_df, roles_df = load_real_cert_data(args.real_data)
        # Load the CERT release's answer key separately to build
        # ground_truth in the same {user_id: bool} shape as the
        # synthetic generator - left manual since the format has
        # varied across CERT releases.
        ground_truth = None
    else:
        log_df, roles_df, ground_truth = generate_synthetic_cert_data()

    run_pipeline(log_df, ground_truth=ground_truth, out_dir=args.out_dir)
