#!/usr/bin/env python3
"""
Generate a large labeled_utterances.csv with synthetic and NYC311-derived text.

Schema:
utterance,intent,machine_id,problem_type,severity,location,timestamp,confidence

Usage (cmd):
  cd /d D:\FINALPROJECT
  python tools\generate_utterances.py 2000

This will:
  - Sample synthetic maintenance utterances across machines, plants, and problems
  - Optionally augment with NYC 311 complaints if available
"""

import sys
import csv
import random
from datetime import datetime, timedelta

import pandas as pd


PROBLEMS = [
    ("overheating", "high"), ("leaking", "medium"), ("vibration", "medium"),
    ("noise", "low"), ("jammed", "medium"), ("not working", "high"),
    ("smoking", "critical"), ("error codes", "high"), ("stuck", "high"),
]
PLANT_NAMES = [
    "Plant A", "Plant B", "Plant C", "Plant D",
    "Plant E", "Plant F", "Plant G", "Plant H"
]
LINES = ["Line 1", "Line 2", "Line 3"]
PLANTS = [f"{p} - {l}" for p in PLANT_NAMES for l in LINES]


def synth_utterance(mid: int) -> dict:
    prob, sev = random.choice(PROBLEMS)
    loc = random.choice(PLANTS)
    machine_id = f"Machine-{mid}"
    style = random.choice([
        f"{machine_id} is {prob}",
        f"{machine_id} {prob} at {loc}",
        f"There's {prob} on {machine_id}",
        f"{machine_id} {prob} right now!",
        f"Need help: {machine_id} {prob}",
    ])
    ts = (datetime.utcnow() - timedelta(minutes=random.randint(0, 10_000))).isoformat()
    return {
        "utterance": style,
        "intent": "report_issue",
        "machine_id": machine_id,
        "problem_type": prob,
        "severity": sev,
        "location": loc,
        "timestamp": ts,
        "confidence": round(random.uniform(0.75, 0.98), 2),
    }


def data_queries() -> list:
    rows = []
    prompts = [
        ("What's the overall maintenance report for Plant A?", "Plant A"),
        ("Give me all open tickets in Plant B", "Plant B"),
        ("Show analytics summary", ""),
        ("List machines in Line 2", "Line 2"),
    ]
    for text, loc in prompts:
        rows.append({
            "utterance": text,
            "intent": "query_data",
            "machine_id": "",
            "problem_type": "",
            "severity": "",
            "location": loc,
            "timestamp": datetime.utcnow().isoformat(),
            "confidence": 0.9,
        })
    return rows


def greetings_and_status() -> list:
    rows = []
    texts = [
        ("hey", "greeting"), ("hello", "greeting"), ("how are you", "system_status"),
        ("are you online?", "system_status"), ("help", "help")
    ]
    for text, intent in texts:
        rows.append({
            "utterance": text,
            "intent": intent,
            "machine_id": "",
            "problem_type": "",
            "severity": "",
            "location": "",
            "timestamp": datetime.utcnow().isoformat(),
            "confidence": 0.85,
        })
    return rows


def _variant_texts(base: str) -> list:
    # Lightweight text variants to increase diversity
    return list({
        base,
        base.capitalize(),
        base + " please",
        base + "!",
        "hey, " + base if not base.startswith("hey") else base,
    })


def upsample_non_issue(rows: list, min_per_intent: int = 200) -> list:
    """Ensure minimum samples for non-issue intents with simple variants."""
    intents = ["greeting", "system_status", "help", "query_data"]
    now = datetime.utcnow()
    # Seed pools
    base_pool = {
        "greeting": ["hi", "hello", "hey there", "good morning"],
        "system_status": ["are you online", "status?", "is the assistant up"],
        "help": ["help", "assist me", "i need help"],
        "query_data": [
            "show maintenance summary",
            "list open tickets",
            "analytics overview",
            "machines in Line 2",
        ],
    }

    # Count current
    from collections import Counter
    c = Counter([r.get("intent", "") for r in rows])
    for intent in intents:
        need = max(0, min_per_intent - c.get(intent, 0))
        if need <= 0:
            continue
        pool = base_pool[intent]
        j = 0
        for _ in range(need):
            base = pool[j % len(pool)]
            j += 1
            text = random.choice(_variant_texts(base))
            rows.append({
                "utterance": text,
                "intent": intent,
                "machine_id": "",
                "problem_type": "",
                "severity": "",
                "location": "",
                "timestamp": (now - timedelta(minutes=random.randint(0, 10000))).isoformat(),
                "confidence": round(random.uniform(0.8, 0.95), 2),
            })
    return rows


def maybe_nyc311(limit: int) -> list:
    try:
        from nyc311_to_labeled import fetch_311, transform_to_labeled  # type: ignore
    except Exception:
        return []
    try:
        df = fetch_311(limit)
        return transform_to_labeled(df).to_dict("records")
    except Exception:
        return []


def main():
    try:
        total = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    except Exception:
        total = 2000

    # Ensure machines exist to reference machine IDs
    try:
        mdf = pd.read_csv("data/machines.csv")
        max_machine = min(len(mdf), 500) if len(mdf) > 0 else 50
    except Exception:
        max_machine = 50

    rows = []
    # Half synthetic issues
    for _ in range(total // 2):
        rows.append(synth_utterance(random.randint(1, max_machine)))

    # Add queries, greetings, help
    rows.extend(data_queries())
    rows.extend(greetings_and_status())

    # NYC311 augmentation (~25% of total)
    target_nyc = total // 4
    rows.extend(maybe_nyc311(target_nyc))

    # Balance: upsample non-issue intents to reduce class imbalance
    rows = upsample_non_issue(rows, min_per_intent=200)

    # Trim to requested total if too many
    if len(rows) > total:
        rows = rows[:total]

    out_path = "data/labeled_utterances.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "utterance", "intent", "machine_id", "problem_type", "severity",
                "location", "timestamp", "confidence"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} utterances to {out_path}")


if __name__ == "__main__":
    main()


