#!/usr/bin/env python3
"""
NYC 311 → labeled_utterances.csv converter

Fetches a sample of NYC 311 service requests and converts them into
our NLU training schema at data/labeled_utterances.csv:

Columns: utterance,intent,machine_id,problem_type,severity,location,timestamp,confidence

Usage (Windows cmd):
  cd /d D:\FINALPROJECT
  python tools\nyc311_to_labeled.py 1000

If no argument is given, defaults to 500 rows.
"""

import sys
import re
from datetime import datetime
from typing import Optional

import pandas as pd


CSV_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"


def infer_severity(complaint_type: str, descriptor: str) -> str:
    text = f"{complaint_type} {descriptor}".lower()
    critical_kw = ["emergency", "hazard", "smoke", "fire", "gas leak", "collapse", "electrical"]
    high_kw = ["heat", "hot", "no heat", "flood", "water main", "sewage", "carbon monoxide"]
    medium_kw = ["leak", "water", "vibration", "broken", "damaged", "not working", "mold"]
    low_kw = ["noise", "graffiti", "litter", "trash", "street light", "pothole"]

    if any(k in text for k in critical_kw):
        return "critical"
    if any(k in text for k in high_kw):
        return "high"
    if any(k in text for k in medium_kw):
        return "medium"
    if any(k in text for k in low_kw):
        return "low"
    return "medium"


def make_utterance(complaint_type: str, descriptor: str, borough: str, address: str) -> str:
    parts = [p for p in [complaint_type, descriptor] if p]
    details = " - ".join(parts) if parts else "Issue reported"
    loc = borough or address or "NYC"
    return f"{details} in {loc}".strip()


def normalize_problem_type(complaint_type: str, descriptor: str) -> str:
    # Prefer descriptor if specific; fallback to complaint_type
    base = (descriptor or complaint_type or "issue").strip().lower()
    # Compact to a simple token set (no commas)
    base = re.sub(r"[^a-z0-9\s]", " ", base)
    base = re.sub(r"\s+", " ", base).strip()
    return base or "issue"


def fetch_311(limit: int) -> pd.DataFrame:
    url = f"{CSV_URL}?$limit={limit}"
    # Pandas reads Socrata CSV directly
    df = pd.read_csv(url)
    return df


def transform_to_labeled(df: pd.DataFrame) -> pd.DataFrame:
    # Expected helpful columns in NYC 311 dataset (some may be missing):
    # complaint_type, descriptor, borough, incident_address, created_date
    complaint = df.get("complaint_type")
    descriptor = df.get("descriptor")
    borough = df.get("borough")
    address = df.get("incident_address")
    created = df.get("created_date")

    rows = []
    for i in range(len(df)):
        ct = str(complaint.iloc[i]) if complaint is not None else ""
        desc = str(descriptor.iloc[i]) if descriptor is not None else ""
        bor = str(borough.iloc[i]) if borough is not None else ""
        addr = str(address.iloc[i]) if address is not None else ""
        ts_raw: Optional[str] = str(created.iloc[i]) if created is not None else ""

        # Build fields
        utter = make_utterance(ct, desc, bor, addr)
        intent = "report_issue"  # 311 rows are mostly user-reported issues
        machine_id = ""  # Unknown for public 311; leave empty for our NLU
        problem_type = normalize_problem_type(ct, desc)
        severity = infer_severity(ct, desc)
        location = bor if bor else (addr if addr else "NYC")

        # Normalize timestamp to ISO if possible
        timestamp = ""
        if ts_raw:
            try:
                dt = pd.to_datetime(ts_raw, errors="coerce")
                if pd.notnull(dt):
                    timestamp = dt.isoformat()
            except Exception:
                timestamp = ""

        rows.append({
            "utterance": utter,
            "intent": intent,
            "machine_id": machine_id,
            "problem_type": problem_type,
            "severity": severity,
            "location": location,
            "timestamp": timestamp,
            "confidence": 0.8,
        })

    return pd.DataFrame(rows)


def main():
    try:
        limit = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    except Exception:
        limit = 500

    print(f"Fetching NYC 311 rows: {limit}")
    df = fetch_311(limit)
    print(f"Source rows: {len(df)}")
    out_df = transform_to_labeled(df)
    out_path = "data/labeled_utterances.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()


