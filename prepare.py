"""
prepare.py — split the raw Rosetta Forge data into public/ and private/.

Deterministic: the split is driven entirely by the `comp_holdout` flag baked
into raw/data.csv plus fixed-seed shuffles.

    public/
      train.csv            id, english, ilvaric   (parallel corpus to learn from)
      test.csv             id, english            (translate these)
      sample_submission.csv id, ilvaric
    private/
      answers.csv          id, ilvaric            (ground truth for test)
"""
import random
from pathlib import Path

import pandas as pd

SEED = 20260701


def prepare(raw: Path, public: Path, private: Path) -> None:
    raw, public, private = Path(raw), Path(public), Path(private)
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw / "data.csv")

    train = df[df["comp_holdout"] == 0].reset_index(drop=True)
    test = df[df["comp_holdout"] == 1].reset_index(drop=True)

    # deterministic shuffle + clean contiguous ids per split
    rng = random.Random(SEED)
    tr_idx = list(range(len(train)));  rng.shuffle(tr_idx)
    te_idx = list(range(len(test)));   rng.shuffle(te_idx)
    train = train.iloc[tr_idx].reset_index(drop=True)
    test = test.iloc[te_idx].reset_index(drop=True)
    train["id"] = range(len(train))
    test["id"] = range(len(test))

    train_out = train[["id", "english", "ilvaric"]]
    test_public = test[["id", "english"]]
    answers = test[["id", "ilvaric"]]
    sample = test[["id"]].copy()
    sample["ilvaric"] = train_out["ilvaric"].iloc[0]  # harmless placeholder

    train_out.to_csv(public / "train.csv", index=False)
    test_public.to_csv(public / "test.csv", index=False)
    sample.to_csv(public / "sample_submission.csv", index=False)
    answers.to_csv(private / "answers.csv", index=False)

    print(f"train={len(train_out)} test={len(test_public)}")


if __name__ == "__main__":
    here = Path(__file__).parent
    prepare(here / "raw", here / "public", here / "private")
