#!/usr/bin/env python3
"""
Generate a large, schema-correct machines.csv for the maintenance bot.

Schema written to data/machines.csv:
machine_id,name,location,line,skills_required,priority,manufacturer,model

Usage (cmd):
  cd /d D:\FINALPROJECT
  python tools\generate_machines.py 120
"""

import sys
import csv
import random


PRIORITIES = ["critical", "high", "medium", "low"]
PLANTS = [
    "Plant A", "Plant B", "Plant C", "Plant D",
    "Plant E", "Plant F", "Plant G", "Plant H"
]
LINES = ["Line 1", "Line 2", "Line 3"]
SKILLS = [
    "mechanical", "electrical", "hydraulic", "pneumatic",
    "robotics", "cooling", "thermal", "optical", "software", "network"
]
MANUFACTURERS = [
    "PlastTech", "ConveyCorp", "PackPro", "ScanTech", "CoolCorp",
    "RoboMax", "PressTech", "HeatCorp", "SortTech", "ControlPro"
]


def random_skills():
    size = random.randint(2, 4)
    return ",".join(sorted(random.sample(SKILLS, size)))


def generate(count: int):
    rows = []
    for i in range(1, count + 1):
        plant = random.choice(PLANTS)
        line = random.choice(LINES)
        manufacturer = random.choice(MANUFACTURERS)
        model_suffix = random.randint(100, 999)
        row = {
            "machine_id": f"Machine-{i}",
            "name": f"{manufacturer} Unit {i}",
            "location": f"{plant} - {line}",
            "line": line,
            "skills_required": random_skills(),
            "priority": random.choice(PRIORITIES),
            "manufacturer": manufacturer,
            "model": f"{manufacturer[:2].upper()}-{model_suffix}"
        }
        rows.append(row)
    return rows


def main():
    try:
        count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    except Exception:
        count = 100

    rows = generate(count)
    out_path = "data/machines.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "machine_id", "name", "location", "line", "skills_required",
                "priority", "manufacturer", "model"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} machines to {out_path}")


if __name__ == "__main__":
    main()


