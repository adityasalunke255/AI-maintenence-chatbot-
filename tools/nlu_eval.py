#!/usr/bin/env python3
"""
NLU Evaluation Harness
- Loads labeled utterances from data/labeled_utterances.csv
- Runs them through the backend NLU engine (in-process import)
- Computes metrics: intent accuracy, per-intent precision/recall, entity exact-match micro-F1
- Calibration (ECE) on confidence, latency stats
- Outputs an HTML report (reports/nlu_eval.html by default)

Usage:
  python tools/nlu_eval.py --limit 500 --output reports/nlu_eval.html --seed 42

Notes:
- Uses current AI_PROVIDER from backend environment/config.
- Requires project to be importable; script assumes it runs from project root or has repo on sys.path.
"""
import os
import sys
import time
import json
import math
import argparse
import random
import statistics as stats
from collections import defaultdict, Counter

import pandas as pd

# Ensure project root on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.best_enhanced_app import nlu_engine  # type: ignore

ENTITY_FIELDS = ["machine_id", "problem_type", "severity", "location"]


def load_dataset(csv_path: str, limit: int = None, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding='utf-8', engine='python', on_bad_lines='skip', comment='#')
    # Normalize columns
    expected_cols = ["utterance", "intent", "machine_id", "problem_type", "severity", "location"]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = ""
    df = df[expected_cols]
    df = df.dropna(subset=["utterance", "intent"])  # drop unlabeled
    if limit is not None and len(df) > limit:
        random.seed(seed)
        df = df.sample(n=limit, random_state=seed)
    return df.reset_index(drop=True)


def run_inference(utterance: str):
    start = time.time()
    result = nlu_engine.process_query(utterance, recent_tickets=[])
    latency = (time.time() - start) * 1000.0
    return result, latency


def compute_metrics(golds, preds, confidences, latencies):
    # Intent metrics
    intents = sorted(list(set(golds) | set(preds)))
    intent_tp = Counter()
    intent_fp = Counter()
    intent_fn = Counter()
    correct = 0
    for g, p in zip(golds, preds):
        if g == p:
            correct += 1
            intent_tp[g] += 1
        else:
            intent_fp[p] += 1
            intent_fn[g] += 1
    accuracy = correct / max(1, len(golds))
    per_intent = {}
    for it in intents:
        tp = intent_tp[it]
        fp = intent_fp[it]
        fn = intent_fn[it]
        prec = tp / max(1, (tp + fp))
        rec = tp / max(1, (tp + fn))
        f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        per_intent[it] = {"precision": prec, "recall": rec, "f1": f1, "support": intent_tp[it] + intent_fn[it]}

    # Entity exact match micro metrics
    ent_correct = 0
    ent_total = 0
    for gold_ent, pred_ent in zip(golds_entities, preds_entities):
        for f in ENTITY_FIELDS:
            ent_total += 1
            g = str((gold_ent.get(f) or "").strip()).lower()
            p = str((pred_ent.get(f) or "").strip()).lower()
            if g == p and g != "":
                ent_correct += 1
    ent_accuracy = ent_correct / max(1, ent_total)

    # Calibration: ECE (10 bins)
    bins = 10
    bin_tot = [0] * bins
    bin_acc = [0] * bins
    for conf, correct_flag in zip(confidences, [g == p for g, p in zip(golds, preds)]):
        b = min(bins - 1, int(conf * bins))
        bin_tot[b] += 1
        bin_acc[b] += 1 if correct_flag else 0
    ece = 0.0
    for b in range(bins):
        if bin_tot[b] == 0:
            continue
        acc_b = bin_acc[b] / bin_tot[b]
        conf_b = (b + 0.5) / bins
        ece += (bin_tot[b] / max(1, len(confidences))) * abs(acc_b - conf_b)

    # Latency
    latency_ms = {
        "p50": stats.median(latencies) if latencies else 0,
        "p95": stats.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies) if latencies else 0,
        "avg": sum(latencies) / max(1, len(latencies)),
        "count": len(latencies)
    }

    return {
        "intent_accuracy": accuracy,
        "per_intent": per_intent,
        "entity_exact_micro": ent_accuracy,
        "ece": ece,
        "latency_ms": latency_ms,
    }


def render_html_report(out_path: str, summary: dict, rows: list):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>NLU Evaluation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1 {{ margin-bottom: 0; }}
    .meta {{ color: #555; margin-bottom: 16px; }}
    .card {{ border: 1px solid #eee; border-radius: 8px; padding: 16px; margin: 12px 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; font-size: 14px; }}
    th {{ background: #f9f9f9; text-align: left; }}
    .small {{ font-size: 12px; color: #666; }}
  </style>
</head>
<body>
  <h1>NLU Evaluation Report</h1>
  <div class="meta">Generated at: {time.ctime()}</div>

  <div class="grid">
    <div class="card"><b>Intent Accuracy</b><br>{summary['intent_accuracy']:.3f}</div>
    <div class="card"><b>Entity Exact (micro)</b><br>{summary['entity_exact_micro']:.3f}</div>
    <div class="card"><b>ECE</b><br>{summary['ece']:.3f}</div>
  </div>

  <div class="card">
    <b>Latency (ms)</b><br>
    p50: {summary['latency_ms']['p50']:.1f} • p95: {summary['latency_ms']['p95']:.1f} • avg: {summary['latency_ms']['avg']:.1f} • n={summary['latency_ms']['count']}
  </div>

  <div class="card">
    <b>Per-intent Metrics</b>
    <table>
      <tr><th>Intent</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
      {''.join(f"<tr><td>{i}</td><td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td><td>{m['support']}</td></tr>" for i,m in summary['per_intent'].items())}
    </table>
  </div>

  <div class="card">
    <b>Samples</b>
    <table>
      <tr><th>#</th><th>Utterance</th><th>Gold Intent</th><th>Pred Intent</th><th>Conf</th><th>Latency ms</th><th>Gold Entities</th><th>Pred Entities</th></tr>
      {''.join(f"<tr><td>{i}</td><td>{r['utterance']}</td><td>{r['gold_intent']}</td><td>{r['pred_intent']}</td><td>{r['confidence']:.2f}</td><td>{r['latency_ms']:.1f}</td><td>{json.dumps(r['gold_entities'])}</td><td>{json.dumps(r['pred_entities'])}</td></tr>" for i,r in enumerate(rows,1))}
    </table>
    <div class="small">Note: entity scoring uses exact match per field (case-insensitive), blanks ignored.</div>
  </div>
</body>
</html>
"""
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"[OK] Wrote report to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=os.path.join(PROJECT_ROOT, 'data', 'labeled_utterances.csv'))
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--output', default=os.path.join(PROJECT_ROOT, 'reports', 'nlu_eval.html'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = load_dataset(args.csv, args.limit, args.seed)
    print(f"Loaded {len(df)} examples from {args.csv}")

    global golds_entities, preds_entities
    golds, preds, confidences, latencies = [], [], [], []
    golds_entities, preds_entities = [], []

    rows = []
    for _, row in df.iterrows():
        utt = str(row['utterance'])
        gold_intent = str(row['intent'])
        gold_ent = {f: str(row.get(f) or '').strip() for f in ENTITY_FIELDS}

        result, latency = run_inference(utt)
        pred_intent = str(result.get('intent', 'unknown'))
        conf = float(result.get('confidence', 0.0) or 0.0)
        pred_ent = {f: str((result.get('extracted_info', {}) or {}).get(f) or '').strip() for f in ENTITY_FIELDS}

        golds.append(gold_intent)
        preds.append(pred_intent)
        confidences.append(conf)
        latencies.append(latency)
        golds_entities.append(gold_ent)
        preds_entities.append(pred_ent)

        rows.append({
            'utterance': utt,
            'gold_intent': gold_intent,
            'pred_intent': pred_intent,
            'confidence': conf,
            'latency_ms': latency,
            'gold_entities': gold_ent,
            'pred_entities': pred_ent,
        })

    summary = compute_metrics(golds, preds, confidences, latencies)
    render_html_report(args.output, summary, rows)


if __name__ == '__main__':
    main()
