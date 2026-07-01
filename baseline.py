"""
baseline.py — difficulty calibration for Rosetta Forge.

Runs two honest, non-cheating baselines and grades them:

  A) Retrieval    : copy the ilvaric of the most token-similar TRAIN english.
  B) Statistical  : IBM Model 1 word alignment (EM) + learned positional
                    reordering  — a competent shallow MT system.

These bracket what shallow methods achieve.  A perfect grammar-inducer scores
1.0 (see grade.py oracle check); these baselines show how far short of that
memorisation / lexical MT fall on the compositional test split.
"""
import re
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import pandas as pd

from grade import grade

HERE = Path(__file__).parent


def tok(s):
    return re.sub(r"[^a-z ]", "", str(s).lower()).split()


# ---------------------------------------------------------------- retrieval
def baseline_retrieval(train, test):
    train_tokens = [set(tok(e)) for e in train["english"]]
    train_il = list(train["ilvaric"])
    preds = []
    for e in test["english"]:
        q = set(tok(e))
        best, bi = -1.0, 0
        for i, t in enumerate(train_tokens):
            j = len(q & t) / max(1, len(q | t))
            if j > best:
                best, bi = j, i
        preds.append(train_il[bi])
    return pd.DataFrame({"id": test["id"], "ilvaric": preds})


# ------------------------------------------------------- IBM Model 1 + order
def baseline_ibm1(train, test, iters=12):
    en_sents = [tok(e) for e in train["english"]]
    il_sents = [str(s).lower().split() for s in train["ilvaric"]]

    vocab_il = {w for s in il_sents for w in s}
    # t[il][en] translation prob, init uniform
    t = defaultdict(lambda: defaultdict(lambda: 1.0 / max(1, len(vocab_il))))
    for _ in range(iters):
        count = defaultdict(lambda: defaultdict(float))
        total = defaultdict(float)
        for en, il in zip(en_sents, il_sents):
            en_null = en + ["<NULL>"]
            for iw in il:
                denom = sum(t[iw][ew] for ew in en_null)
                if denom == 0:
                    continue
                for ew in en_null:
                    d = t[iw][ew] / denom
                    count[iw][ew] += d
                    total[ew] += d
        for iw in list(count.keys()):
            for ew in count[iw]:
                if total[ew] > 0:
                    t[iw][ew] = count[iw][ew] / total[ew]

    # best ilvaric token per english token
    best_il = {}
    en_vocab = {w for s in en_sents for w in s}
    for ew in en_vocab:
        cands = [(t[iw][ew], iw) for iw in vocab_il if t[iw][ew] > 0]
        if cands:
            best_il[ew] = max(cands)[1]

    # learned mean normalized position of each ilvaric token
    pos_sum = Counter()
    pos_cnt = Counter()
    for il in il_sents:
        L = max(1, len(il) - 1)
        for j, w in enumerate(il):
            pos_sum[w] += j / L
            pos_cnt[w] += 1
    mean_pos = {w: pos_sum[w] / pos_cnt[w] for w in pos_cnt}

    preds = []
    for e in test["english"]:
        out = []
        for ew in tok(e):
            iw = best_il.get(ew)
            if iw and iw != "<NULL>":
                out.append(iw)
        # dedupe preserving best, then order by learned position
        seen = set()
        uniq = []
        for w in out:
            if w not in seen:
                seen.add(w)
                uniq.append(w)
        uniq.sort(key=lambda w: mean_pos.get(w, 0.5))
        preds.append(" ".join(uniq))
    return pd.DataFrame({"id": test["id"], "ilvaric": preds})


def main():
    train = pd.read_csv(HERE / "public" / "train.csv")
    test = pd.read_csv(HERE / "public" / "test.csv")
    answers = pd.read_csv(HERE / "private" / "answers.csv")

    retr = baseline_retrieval(train, test)
    print("A) retrieval        :", round(grade(retr, answers), 4))

    ibm = baseline_ibm1(train, test)
    print("B) IBM1 + reorder   :", round(grade(ibm, answers), 4))

    # also grade on a random in-distribution style check: copy gold => 1.0
    print("   (oracle gold     :", round(grade(answers.rename(columns={'ilvaric':'ilvaric'}), answers), 4), ")")


if __name__ == "__main__":
    main()
