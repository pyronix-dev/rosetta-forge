"""
grade.py — score a Rosetta Forge submission.

Metric: mean over test sentences of a per-sentence blend of
    * exact match       (whole-string, after normalisation)  weight 0.5
    * chrF (char n-gram F-score, n=1..6, beta=2)              weight 0.5

chrF gives partial credit for getting the roots / most morphemes right, while
the exact-match term makes correct handling of the withheld grammatical
combinations genuinely matter.  Both terms are in [0, 1] so the final score is
in [0, 1]; higher is better.
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

CHRF_N = 6
CHRF_BETA = 2.0


def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _ngram_counts(chars, n):
    return Counter(tuple(chars[i:i + n]) for i in range(len(chars) - n + 1))


def chrf(pred, gold, n=CHRF_N, beta=CHRF_BETA):
    p = _norm(pred).replace(" ", "")
    g = _norm(gold).replace(" ", "")
    if len(g) == 0 and len(p) == 0:
        return 1.0
    if len(p) == 0 or len(g) == 0:
        return 0.0
    fs = []
    b2 = beta * beta
    for k in range(1, n + 1):
        pc = _ngram_counts(p, k)
        gc = _ngram_counts(g, k)
        if not pc or not gc:
            continue
        overlap = sum((pc & gc).values())
        prec = overlap / max(1, sum(pc.values()))
        rec = overlap / max(1, sum(gc.values()))
        if prec + rec == 0:
            fs.append(0.0)
        else:
            fs.append((1 + b2) * prec * rec / (b2 * prec + rec))
    return float(np.mean(fs)) if fs else 0.0


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    sub = submission.copy()
    ans = answers.copy()

    # locate the prediction column flexibly
    pred_col = None
    for c in ["ilvaric", "prediction", "pred", "translation"]:
        if c in sub.columns:
            pred_col = c
            break
    if pred_col is None:
        # fall back to the first non-id column
        others = [c for c in sub.columns if c != "id"]
        if not others:
            raise ValueError("submission has no prediction column")
        pred_col = others[0]
    if "id" not in sub.columns or "id" not in ans.columns:
        raise ValueError("both submission and answers need an 'id' column")

    sub = sub[["id", pred_col]].rename(columns={pred_col: "pred"})
    sub = sub.drop_duplicates("id", keep="last")
    merged = ans.merge(sub, on="id", how="left")
    merged["pred"] = merged["pred"].fillna("")

    scores = []
    for _, row in merged.iterrows():
        gold = _norm(row["ilvaric"])
        pred = _norm(row["pred"])
        exact = 1.0 if pred == gold else 0.0
        scores.append(0.6 * exact + 0.4 * chrf(pred, gold))
    return float(np.mean(scores)) if scores else 0.0


if __name__ == "__main__":
    from pathlib import Path
    here = Path(__file__).parent
    ans = pd.read_csv(here / "private" / "answers.csv")
    # sanity: grading the gold answers against themselves must give 1.0
    gold_sub = ans.rename(columns={"ilvaric": "ilvaric"})
    print("oracle (gold vs gold):", grade(gold_sub, ans))
