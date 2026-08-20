# Insider Threat Timeline Reconstruction

A forensic anomaly-detection pipeline that ingests multi-source organizational
activity logs (logon, email, web, file, removable device) and reconstructs a
chronological "breach timeline" for users exhibiting insider-threat behavior —
rather than just flagging isolated anomalous events.

Built around the [CERT Insider Threat Dataset](https://www.kaggle.com/datasets/andrihjonior/cert-insider-threat-dataset-r4-2)
(release r4.2), the standard public benchmark for insider-threat detection
research, originally from Carnegie Mellon University's Software Engineering
Institute.

## Why this project

Most anomaly detection projects stop at "here is a list of flagged events."
The harder and more forensically useful problem is: **given a flagged user,
what actually happened, in what order?** This project's `timeline_reconstruction`
module chains flagged events per user into a readable narrative — e.g.

```
=== Timeline for EMP0022 [TRUE INSIDER] ===
   [2026-01-24 02:09] FIRST-EVER removable device connect (USB-EMP0022) — score 0.89
   [2026-01-24 02:49] Email to never-before-contacted domain 'personal-webmail-x.com' — score 0.54
   [2026-01-25 04:21] Email to never-before-contacted domain 'file-upload-anon.net' — score 0.53
   [2026-01-27 04:43] Email to never-before-contacted domain 'external-drop.io' — score 0.55
```

This is a natural extension of the anomaly-detection ensemble approach used in
an earlier project of mine (rule-based heuristics + unsupervised outlier
scoring, applied there to license-plate fraud detection) — applied here to a
different domain, with the same hybrid architecture.

## Pipeline

1. **`data_loader.py`** — loads and normalizes CERT r4.2 CSVs into a unified
   event schema (`user, timestamp, activity_type, target, detail, source_file`).
   Includes a schema-compatible **synthetic data generator** with planted
   insider scenarios and known ground truth, so the pipeline is runnable and
   testable without the real dataset on hand.
2. **`baseline.py`** — builds a per-user "normal behavior" profile from an
   early training window of each user's timeline (explicitly *not* the whole
   log, to avoid the baseline being contaminated by the very anomalies it's
   meant to detect), then engineers deviation features: off-hours activity,
   first-time-seen contacts/hosts/domains, first-ever device use, and
   per-user daily volume z-scores for file/email activity.
3. **`anomaly_detection.py`** — hybrid scoring: a rule-based layer for
   high-precision documented insider-threat indicators, combined with an
   Isolation Forest layer to catch subtler combinations, blended into a
   weighted `combined_score`. Includes an explicit user-level evaluation
   against ground truth (precision/recall/F1), joined on `user` rather than
   by positional row alignment.
4. **`timeline_reconstruction.py`** — chains each flagged user's flagged
   events chronologically into a human-readable forensic narrative.
5. **`visualize.py`** — renders a per-user event timeline scatter plot
   (`timeline.png`), color-coded by anomaly score.
6. **`main.py`** — runs the full pipeline end-to-end.

## Usage

```bash
pip install pandas scikit-learn matplotlib

# Run on built-in synthetic demo data (no download needed):
python main.py

# Run on the real CERT r4.2 dataset:
#   1. Download from Kaggle (link above) and unzip into a folder, e.g. ./cert_data/
#   2. python main.py --real-data ./cert_data/
```

Note: when using real CERT data, you'll need to separately load the release's
answer key (documents which user IDs correspond to the planted insider
scenarios) to get `ground_truth` in the same `{user_id: bool}` shape the
synthetic generator produces — this is left as a manual step in `main.py`
since the answer-key format has varied slightly across CERT dataset releases.

## Results on synthetic demo data

Running the default synthetic dataset (40 users, 30 days, 4 planted insiders)
produces:

| Metric | Value |
|---|---|
| Recall | 1.00 |
| Precision | 0.44 |
| F1 | 0.62 |
| Accuracy | 0.875 |

Recall of 1.0 means every planted insider was caught. Precision is moderate —
a handful of benign users get flagged for a single first-time-contacted email
domain, which is realistic (and adjustable via `FLAG_THRESHOLD` in
`anomaly_detection.py`, trading recall for precision depending on the
use case — e.g. a SOC analyst triaging alerts might want higher precision,
while a compliance sweep might prioritize recall).

## Known limitations

- The synthetic generator's insider scenarios are simpler than the real
  CERT dataset's documented scenarios (which include slower-burn behaviors
  like gradual job-searching before exfiltration) — the real dataset is
  needed for a fully realistic evaluation.
- The Isolation Forest layer is fit on the full feature set at once rather
  than per-role; a role-conditioned model (e.g. separate baselines for
  admins vs. analysts) would likely reduce false positives further.
- Visualization uses matplotlib rather than an interactive tool like Plotly;
  swapping in Plotly is straightforward since the input data shape is
  unchanged.
