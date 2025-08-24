#!/usr/bin/env python3
"""
Generate a large, schema-correct technicians.csv for the maintenance bot.

Schema written to data/technicians.csv:
tech_id,name,skills,location,shift,current_load,max_load,phone,email,status

Usage (cmd):
  cd /d D:\FINALPROJECT
  python tools\generate_technicians.py 80
"""

import sys
import csv
import random


FIRST = [
    "Arya", "Jaya", "Raj", "Priya", "Amit", "Sita", "Vikram", "Meera",
    "Rohit", "Anita", "Neha", "Kunal", "Alok", "Pooja", "Rahul", "Isha",
]
LAST = [
    "Kumar", "Singh", "Patel", "Sharma", "Reddy", "Verma", "Gupta", "Joshi",
    "Desai", "Mehta", "Bhosale", "Ghosh", "Banerjee", "Tripathi", "Iyer", "Nair",
]
SKILLS = [
    "mechanical", "electrical", "hydraulic", "pneumatic",
    "robotics", "cooling", "thermal", "optical", "software", "network"
]
PLANTS = ["Plant A", "Plant B"]
SHIFTS = ["day", "night"]


def random_skills():
    size = random.randint(2, 4)
    return ",".join(sorted(random.sample(SKILLS, size)))


def generate(count: int):
    rows = []
    for i in range(1, count + 1):
        first = random.choice(FIRST)
        last = random.choice(LAST)
        name = f"{first} {last}"
        plant = random.choice(PLANTS)
        shift = random.choice(SHIFTS)
        max_load = random.choice([4, 5, 6])
        current_load = random.randint(0, max_load - 1)
        skills = random_skills()
        email = f"{first.lower()}.{last.lower()}@company.com"
        phone = f"+91-9{random.randint(1000,9999)}-{random.randint(10000,99999)}"
        rows.append({
            "tech_id": f"tech_{i:03d}",
            "name": name,
            "skills": skills,
            "location": plant,
            "shift": shift,
            "current_load": current_load,
            "max_load": max_load,
            "phone": phone,
            "email": email,
            "status": "available" if current_load < max_load else "busy",
        })
    return rows


def main():
    try:
        count = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    except Exception:
        count = 60

    rows = generate(count)
    out_path = "data/technicians.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "tech_id", "name", "skills", "location", "shift",
                "current_load", "max_load", "phone", "email", "status"
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} technicians to {out_path}")


if __name__ == "__main__":
    main()


