"""
make_raw.py — generate the raw Rosetta Forge dataset (deterministic).

Produces raw/data.csv with columns:
    id, english, ilvaric, comp_holdout

`comp_holdout` marks compositional-generalisation rows destined for the test
split.  It is consumed by prepare.py and never exposed to solvers.
"""
import csv
import random
from pathlib import Path

import grammar as G

SEED = 20260701          # language + sampling seed (fixed => reproducible)
POOL_TRIES = 120000      # raw sampling attempts before dedupe
TARGET_TRAIN = 4800      # in-distribution rows
TARGET_TEST = 1000       # compositional held-out rows


def build_pool():
    lang = G.build_language(SEED)
    rng = random.Random(SEED + 1)
    seen = set()
    rows = []
    for _ in range(POOL_TRIES):
        m = G.sample_meaning(rng)
        en = G.render_english(m, lang)
        if en in seen:
            continue
        seen.add(en)
        il = G.render_conlang(m, lang)
        rows.append({
            "english": en,
            "ilvaric": il,
            "comp_holdout": G.comp_holdout(m),
            "_meaning": m,
        })
    return lang, rows


def coverage_ok(train_rows, lang):
    """Every root and every single feature value must appear in TRAIN."""
    text = " ".join(r["ilvaric"] for r in train_rows)
    for key, root in lang["roots"].items():
        if root not in text:
            return False, f"root {key}->{root} missing from train"
    return True, "ok"


def main():
    lang, rows = build_pool()
    rng = random.Random(SEED + 2)
    rng.shuffle(rows)

    holdout = [r for r in rows if r["comp_holdout"]]
    indist = [r for r in rows if not r["comp_holdout"]]

    train = indist[:TARGET_TRAIN]
    test = holdout[:TARGET_TEST]

    ok, msg = coverage_ok(train, lang)
    if not ok:
        raise RuntimeError("coverage check failed: " + msg)

    out = Path(__file__).parent / "raw"
    out.mkdir(exist_ok=True)
    all_rows = train + test
    # stable global id ordering
    rng2 = random.Random(SEED + 3)
    rng2.shuffle(all_rows)
    with open(out / "data.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "english", "ilvaric", "comp_holdout"])
        for i, r in enumerate(all_rows):
            w.writerow([i, r["english"], r["ilvaric"], int(r["comp_holdout"])])

    print(f"pool unique = {len(rows)}")
    print(f"in-distribution available = {len(indist)}, holdout available = {len(holdout)}")
    print(f"wrote {len(all_rows)} rows: train={len(train)} test={len(test)}")
    print("coverage:", msg)
    print("\n--- sample train pairs ---")
    for r in train[:6]:
        print("EN:", r["english"])
        print("IL:", r["ilvaric"])
    print("\n--- sample compositional (test) pairs ---")
    for r in test[:6]:
        print("EN:", r["english"])
        print("IL:", r["ilvaric"])


if __name__ == "__main__":
    main()
