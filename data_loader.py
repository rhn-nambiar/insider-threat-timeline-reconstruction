"""
Loads insider-threat activity logs in the CERT r4.2 schema.

Two modes:
  1. Real data: point at a folder with the real CERT r4.2 CSVs
     (logon.csv, email.csv, http.csv, file.csv, device.csv, ldap.csv)
     and load_real_cert_data() normalizes them.
  2. Synthetic fallback: generate_synthetic_cert_data() builds a
     dataset in the same unified schema so the rest of the pipeline is
     runnable without the real dataset on hand.

Unified schema:
    user            str
    timestamp       datetime
    activity_type   str   logon, logoff, email, http, file, device_connect, device_disconnect
    target          str   host / recipient domain / url domain / filename / device id
    detail          str   optional free-text
    source_file     str   which raw log file this row came from
"""

import random
import datetime as dt
import pandas as pd
import os

RAW_FILES = ["logon.csv", "email.csv", "http.csv", "file.csv", "device.csv", "ldap.csv"]


def load_real_cert_data(data_dir):
    events = []

    logon_path = os.path.join(data_dir, "logon.csv")
    if os.path.exists(logon_path):
        df = pd.read_csv(logon_path, parse_dates=["date"])
        for _, r in df.iterrows():
            activity = "logon" if str(r["activity"]).lower() == "logon" else "logoff"
            events.append((r["user"], r["date"], activity, r.get("pc", ""), "", "logon.csv"))

    email_path = os.path.join(data_dir, "email.csv")
    if os.path.exists(email_path):
        df = pd.read_csv(email_path, parse_dates=["date"])
        for _, r in df.iterrows():
            to_domain = str(r.get("to", "")).split("@")[-1] if "@" in str(r.get("to", "")) else str(r.get("to", ""))
            events.append((r["user"], r["date"], "email", to_domain, f"size={r.get('size','')}", "email.csv"))

    http_path = os.path.join(data_dir, "http.csv")
    if os.path.exists(http_path):
        df = pd.read_csv(http_path, parse_dates=["date"])
        for _, r in df.iterrows():
            url = str(r.get("url", ""))
            domain = url.split("/")[2] if url.startswith("http") and len(url.split("/")) > 2 else url
            events.append((r["user"], r["date"], "http", domain, "", "http.csv"))

    file_path = os.path.join(data_dir, "file.csv")
    if os.path.exists(file_path):
        df = pd.read_csv(file_path, parse_dates=["date"])
        for _, r in df.iterrows():
            events.append((r["user"], r["date"], "file", r.get("filename", ""), str(r.get("activity", "")), "file.csv"))

    device_path = os.path.join(data_dir, "device.csv")
    if os.path.exists(device_path):
        df = pd.read_csv(device_path, parse_dates=["date"])
        for _, r in df.iterrows():
            activity = "device_connect" if str(r["activity"]).lower() == "connect" else "device_disconnect"
            events.append((r["user"], r["date"], activity, r.get("pc", ""), "", "device.csv"))

    log_df = pd.DataFrame(events, columns=["user", "timestamp", "activity_type", "target", "detail", "source_file"])
    log_df = log_df.sort_values(["user", "timestamp"]).reset_index(drop=True)

    ldap_path = os.path.join(data_dir, "ldap.csv")
    roles_df = pd.read_csv(ldap_path) if os.path.exists(ldap_path) else pd.DataFrame()

    return log_df, roles_df


def generate_synthetic_cert_data(n_users=40, n_days=30, insider_fraction=0.1, seed=42):
    """
    Generates a schema-compatible synthetic dataset with a known set of
    planted insiders, so the pipeline has ground truth to validate
    against.

    Returns:
        log_df: unified event log
        roles_df: user -> role mapping
        ground_truth: dict[user] -> bool
    """
    rng = random.Random(seed)

    roles = ["analyst", "hr", "finance", "engineer", "admin"]
    users = [f"EMP{str(i).zfill(4)}" for i in range(n_users)]
    user_roles = {u: rng.choice(roles) for u in users}

    n_insiders = max(1, int(n_users * insider_fraction))
    insiders = set(rng.sample(users, n_insiders))

    normal_domains = ["company-partner.com", "vendor-portal.com", "internal-wiki.com", "news.com"]
    normal_hosts = [f"PC-{str(i).zfill(3)}" for i in range(10)]
    suspicious_domains = ["file-upload-anon.net", "personal-webmail-x.com", "external-drop.io"]

    start_date = dt.datetime(2026, 1, 1)
    events = []

    for user in users:
        role = user_roles[user]
        home_host = rng.choice(normal_hosts)
        is_insider = user in insiders

        for day in range(n_days):
            date = start_date + dt.timedelta(days=day)

            logon_hour = rng.randint(8, 10)
            logoff_hour = rng.randint(16, 18)
            logon_time = date.replace(hour=logon_hour, minute=rng.randint(0, 59))
            logoff_time = date.replace(hour=logoff_hour, minute=rng.randint(0, 59))
            events.append((user, logon_time, "logon", home_host, "", "logon.csv"))
            events.append((user, logoff_time, "logoff", home_host, "", "logon.csv"))

            for _ in range(rng.randint(1, 3)):
                t = date.replace(hour=rng.randint(9, 17), minute=rng.randint(0, 59))
                events.append((user, t, "email", rng.choice(normal_domains), "size=normal", "email.csv"))
            for _ in range(rng.randint(1, 4)):
                t = date.replace(hour=rng.randint(9, 17), minute=rng.randint(0, 59))
                events.append((user, t, "http", rng.choice(normal_domains), "", "http.csv"))

            if is_insider and day >= n_days - 7:
                off_hour_time = date.replace(hour=rng.choice([1, 2, 3, 23]), minute=rng.randint(0, 59))
                events.append((user, off_hour_time, "logon", home_host, "off-hours", "logon.csv"))

                device_time = off_hour_time + dt.timedelta(minutes=5)
                events.append((user, device_time, "device_connect", f"USB-{user}", "first-time-device", "device.csv"))
                for _ in range(rng.randint(5, 15)):
                    ft = device_time + dt.timedelta(minutes=rng.randint(1, 30))
                    events.append((user, ft, "file", f"confidential_doc_{rng.randint(1,999)}.docx", "copy-to-removable", "file.csv"))

                email_time = device_time + dt.timedelta(minutes=40)
                events.append((user, email_time, "email", rng.choice(suspicious_domains), "size=large-attachment", "email.csv"))

                events.append((user, email_time + dt.timedelta(minutes=10), "logoff", home_host, "off-hours", "logon.csv"))

    log_df = pd.DataFrame(events, columns=["user", "timestamp", "activity_type", "target", "detail", "source_file"])
    log_df = log_df.sort_values(["user", "timestamp"]).reset_index(drop=True)

    roles_df = pd.DataFrame({"user": list(user_roles.keys()), "role": list(user_roles.values())})
    ground_truth = {u: (u in insiders) for u in users}

    return log_df, roles_df, ground_truth


if __name__ == "__main__":
    log_df, roles_df, gt = generate_synthetic_cert_data()
    print("Generated", len(log_df), "events for", log_df['user'].nunique(), "users")
    print("Planted insiders:", [u for u, v in gt.items() if v])
    print(log_df.head(10))
