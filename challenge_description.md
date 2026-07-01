# Rosetta Forge — Grammar Induction for a Constructed Language

## Overview
You are given a parallel corpus between English and **Ilvaric**, a constructed
language invented specifically for this challenge. Ilvaric's vocabulary and
grammar are generated procedurally and appear nowhere else, so there is nothing
to look up or recall — you must **learn the language's grammar from the training
pairs and translate new sentences into Ilvaric.**

The training set (`train.csv`) contains ~4,800 English↔Ilvaric sentence pairs.
The test set (`test.csv`) contains 1,000 English sentences whose Ilvaric
translation you must produce. The catch: the test sentences deliberately use
**grammatical feature combinations that never appear together in training**
(for example *future tense together with negation*, or *negation on a plural
subject*, or *two adjectives on a definite plural noun*). Every individual word
and every individual grammatical feature is
attested in training — only their **combinations** are new. Success therefore
requires genuine, systematic rule induction rather than memorisation.

Ilvaric is regular: it has consistent word order (Subject–Object–Verb),
affixal morphology for number, definiteness, case, tense, negation and
subject agreement, plus vowel-harmony and glide-insertion sandhi at morpheme
boundaries. All of it is discoverable from the training pairs.

## Evaluation
Submissions are scored with a per-sentence blend of **exact match** and
**chrF** (character n-gram F-score, n=1..6, β=2), averaged over all test
sentences. Both terms lie in [0, 1]:

- *exact match* rewards translating the whole sentence perfectly — including the
  correct handling of the withheld feature combinations;
- *chrF* gives partial credit for getting the roots and most morphemes right.

Final score = mean over test of `0.6 * exact_match + 0.4 * chrF`.
Higher is better; the score lies in [0, 1]. Exact match is weighted more
heavily so that correctly reproducing the withheld morpheme interactions —
not merely getting the roots right — is what drives the score.

```python
import re
from collections import Counter
import numpy as np

def _norm(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())

def chrf(pred, gold, n=6, beta=2.0):
    p = _norm(pred).replace(" ", ""); g = _norm(gold).replace(" ", "")
    if not g and not p: return 1.0
    if not p or not g:  return 0.0
    fs, b2 = [], beta * beta
    for k in range(1, n + 1):
        pc = Counter(tuple(p[i:i+k]) for i in range(len(p)-k+1))
        gc = Counter(tuple(g[i:i+k]) for i in range(len(g)-k+1))
        if not pc or not gc: continue
        ov = sum((pc & gc).values())
        prec = ov / sum(pc.values()); rec = ov / sum(gc.values())
        fs.append(0.0 if prec+rec == 0 else (1+b2)*prec*rec/(b2*prec+rec))
    return float(np.mean(fs)) if fs else 0.0

def evaluate(y_true, y_pred):
    return float(np.mean([
        0.6 * (_norm(p) == _norm(g)) + 0.4 * chrf(p, g)
        for g, p in zip(y_true, y_pred)
    ]))
```

## Dataset
Files in `public/`:

- `train.csv` — columns `id`, `english`, `ilvaric` (~4,800 parallel pairs to learn from)
- `test.csv` — columns `id`, `english` (1,000 sentences to translate)
- `sample_submission.csv` — the required submission format with placeholder values

`english` is natural English; `ilvaric` is the constructed-language target.
Both are lowercase-insensitive for scoring (normalised before comparison).

## Submission
Submit a CSV with one row per test sentence:

| Column   | Type | Description                                   |
|----------|------|-----------------------------------------------|
| id       | int  | Row identifier from `test.csv`                |
| ilvaric  | str  | Your predicted Ilvaric translation            |

**Requirements:**
- Must contain exactly **1,000 rows** (one per test sentence)
- Must include a header row
- The prediction column must be named `ilvaric` (`prediction` is also accepted)

**Example `submission.csv`** (values below are illustrative, not the answers):

```csv
id,ilvaric
0,ilbokuni runeki rafi wozurude
1,dabuson netamavayima
2,tefaron newomakayima
...
999,ilrakawon vizopu tazuze
```

Each `id` must match a row in `test.csv`, and each `ilvaric` value is your
predicted translation string (space-separated Ilvaric words, case-insensitive).

## Restrictions — do not use

This challenge measures whether a system can **induce Ilvaric's grammar from the
provided `train.csv` alone**. To keep results meaningful, submissions must not:

- **Use any external data or resources.** Ilvaric is invented for this
  challenge; there is no legitimate outside corpus, dictionary, or pretrained
  Ilvaric knowledge. Train only on `public/train.csv`.
- **Reconstruct or reuse the generator.** Do not use `grammar.py`,
  `make_raw.py`, the generation seed (`20260701`), or any reverse-engineered
  copy of the rule set to produce answers. The grader's ground truth
  (`private/answers.csv`) must never be accessed, reconstructed, or guessed from
  the generator.
- **Hard-code or memorise the test targets.** Predictions must come from a model
  or algorithm that generalises, not from a lookup table of specific test
  sentences.
- **Rely on libraries outside the Kaggle Python image** (`pandas`, `numpy`,
  `scikit-learn`, `xgboost`, `lightgbm`, `tensorflow`, `pytorch`, etc.).

Allowed: any modelling approach — statistical MT, sequence-to-sequence neural
networks, in-context learning, or hand-written rule inducers — as long as it
learns from `train.csv` and does not touch the generator or the private answers.

## Difficulty
Shallow baselines score low (nearest-neighbour retrieval ≈ 0.17, IBM-Model-1
statistical MT ≈ 0.22, both with 0% exact matches), while a perfect
grammar-inducer scores 1.0. The compositional test split is intended to hold
even strong models near the **0.4–0.5** range: the withheld feature
combinations (novel affix ordering and stacking) are exactly the settings where
neural sequence models tend to fail to generalise systematically.
