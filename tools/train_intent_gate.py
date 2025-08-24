#!/usr/bin/env python3
"""
Train a lightweight local intent classifier (intent gate) from labeled_utterances.csv.
- Uses TF-IDF + LogisticRegression
- Saves a joblib artifact with vectorizer, classifier, and labels

Usage:
  python tools/train_intent_gate.py --csv data/labeled_utterances.csv --output models/intent_gate.pkl --limit 5000 --seed 42
"""
import os
import sys
import argparse
import random
import json
from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def load_data(csv_path: str, limit: int = None, seed: int = 42) -> Tuple[pd.Series, pd.Series]:
    df = pd.read_csv(csv_path, encoding='utf-8', engine='python', on_bad_lines='skip', comment='#')
    if 'utterance' not in df.columns or 'intent' not in df.columns:
        raise ValueError('CSV must contain columns: utterance, intent')
    df = df[['utterance', 'intent']].dropna()
    df['utterance'] = df['utterance'].astype(str).str.strip()
    df['intent'] = df['intent'].astype(str).str.strip()
    df = df[(df['utterance'] != '') & (df['intent'] != '')]
    if limit is not None and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)
    return df['utterance'], df['intent']


def train_gate(X_text: pd.Series, y: pd.Series, seed: int = 42):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98, lowercase=True)
    X = vec.fit_transform(X_text)
    clf = LogisticRegression(max_iter=200, n_jobs=None, class_weight='balanced', solver='lbfgs')
    clf.fit(X, y)
    return vec, clf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=os.path.join(PROJECT_ROOT, 'data', 'labeled_utterances.csv'))
    parser.add_argument('--output', default=os.path.join(PROJECT_ROOT, 'models', 'intent_gate.pkl'))
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    X_text, y = load_data(args.csv, args.limit, args.seed)

    # Drop rare classes that appear fewer than 2 times (required for stratified split)
    vc = y.value_counts()
    keep_labels = set(vc[vc >= 2].index)
    if len(keep_labels) < len(vc):
        mask = y.isin(keep_labels)
        dropped = int((~mask).sum())
        if dropped:
            print(f"[WARN] Dropping {dropped} samples from rare classes (<2). Remaining classes: {len(keep_labels)}")
        X_text, y = X_text[mask], y[mask]

    # Ensure we still have at least two classes
    if y.nunique() < 2:
        raise ValueError("Not enough classes after filtering to train the intent gate (need >=2).")

    # Prefer stratified split; fallback to non-stratified if it still fails
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_text, y, test_size=0.2, random_state=args.seed, stratify=y
        )
    except Exception as e:
        print(f"[WARN] Stratified split failed: {e}. Falling back to non-stratified split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_text, y, test_size=0.2, random_state=args.seed, stratify=None
        )
    vec, clf = train_gate(X_train, y_train, args.seed)

    # Evaluate
    y_pred = clf.predict(vec.transform(X_test))
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f} on {len(y_test)} samples")
    try:
        print(classification_report(y_test, y_pred))
    except Exception:
        pass

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    artifact = {
        'vectorizer': vec,
        'clf': clf,
        'labels': list(clf.classes_)
    }
    joblib.dump(artifact, args.output)
    print(f"[OK] Saved intent gate to {args.output}")


if __name__ == '__main__':
    main()
