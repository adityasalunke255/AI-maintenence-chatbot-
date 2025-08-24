#!/usr/bin/env python3
"""
Batch retraining job for the local intent gate.
- Merge human labels from data/reviews.csv into data/labeled_utterances.csv (with backup & dedup)
- Retrain the gate via tools/train_intent_gate.py
- Evaluate via tools/nlu_eval.py and store HTML report under reports/

Usage:
  python tools/batch_retrain.py --dry-run false --eval-limit 500 --seed 42

Notes:
- Creates a timestamped backup of data/labeled_utterances.csv before merging.
- Deduplicates by (utterance,intent) pair; keeps first occurrence.
- Leaves reviews.csv intact for auditing.
"""
import os
import sys
import argparse
import shutil
import subprocess
from datetime import datetime
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
LU_PATH = os.path.join(DATA_DIR, 'labeled_utterances.csv')
REVIEWS_PATH = os.path.join(DATA_DIR, 'reviews.csv')
GATE_PATH = os.path.join(MODELS_DIR, 'intent_gate.pkl')
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, 'tools', 'train_intent_gate.py')
EVAL_SCRIPT = os.path.join(PROJECT_ROOT, 'tools', 'nlu_eval.py')


def load_labeled(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing {csv_path}")
    df = pd.read_csv(csv_path, encoding='utf-8', engine='python', on_bad_lines='skip', comment='#')
    # Normalize minimal schema used by train/eval
    for c in ["utterance","intent","machine_id","problem_type","severity","location"]:
        if c not in df.columns:
            df[c] = ""
    return df[["utterance","intent","machine_id","problem_type","severity","location"]]


def load_reviews(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=["utterance","intent","machine_id","problem_type","severity","location"])  # empty
    df = pd.read_csv(csv_path, encoding='utf-8', engine='python', on_bad_lines='skip')
    # Map columns to labeled schema
    mapping = {
        'utterance': 'utterance',
        'intent': 'intent',
        'machine_id': 'machine_id',
        'problem_type': 'problem_type',
        'severity': 'severity',
        'location': 'location',
    }
    for src, dst in list(mapping.items()):
        if src not in df.columns:
            df[src] = ""
    out = df[list(mapping.keys())].rename(columns=mapping)
    # Clean
    out = out.fillna("")
    out['utterance'] = out['utterance'].astype(str).str.strip()
    out['intent'] = out['intent'].astype(str).str.strip()
    out = out[(out['utterance'] != "") & (out['intent'] != "")]
    return out


def backup_file(path: str) -> str:
    ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    backup = f"{path}.bak_{ts}"
    shutil.copy2(path, backup)
    return backup


def merge_and_save(labeled: pd.DataFrame, reviews: pd.DataFrame, dry_run: bool) -> int:
    if reviews.empty:
        return 0
    merged = pd.concat([labeled, reviews], axis=0, ignore_index=True)
    # Dedup by utterance+intent (case-insensitive)
    merged['_key'] = (merged['utterance'].str.lower().str.strip() + '||' + merged['intent'].str.lower().str.strip())
    merged = merged.drop_duplicates('_key', keep='first').drop(columns=['_key'])
    if not dry_run:
        backup_file(LU_PATH)
        merged.to_csv(LU_PATH, index=False, encoding='utf-8')
    return len(merged) - len(labeled)


def run_cmd(cmd: list):
    print('[RUN]', ' '.join(cmd))
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', type=lambda v: str(v).lower() in ('1','true','yes'), default=False)
    ap.add_argument('--eval-limit', type=int, default=500)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    labeled = load_labeled(LU_PATH)
    reviews = load_reviews(REVIEWS_PATH)
    print(f"Loaded labeled: {len(labeled)}, reviews: {len(reviews)}")

    added = merge_and_save(labeled, reviews, args.dry_run)
    print(f"Merged + deduped. Added {added} new rows{' (dry-run)' if args.dry_run else ''}.")

    # Retrain
    if not args.dry_run:
        run_cmd([sys.executable, TRAIN_SCRIPT, '--csv', LU_PATH, '--output', GATE_PATH, '--seed', str(args.seed)])
    else:
        print('[SKIP] Retrain (dry-run)')

    # Evaluate
    out_report = os.path.join(REPORTS_DIR, f"nlu_eval_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html")
    run_cmd([sys.executable, EVAL_SCRIPT, '--csv', LU_PATH, '--limit', str(args.eval_limit), '--output', out_report, '--seed', str(args.seed)])
    print(f"[OK] Report: {out_report}")


if __name__ == '__main__':
    main()
