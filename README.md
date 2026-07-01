# Rosetta Forge — Machine Learning Challenge (NLP)

Grammar induction for **Ilvaric**, a constructed language invented for this
challenge. Solvers learn Ilvaric's grammar from an English↔Ilvaric parallel
corpus and translate held-out sentences whose grammatical feature
*combinations* never appear in training (compositional generalisation).

## Contents
| File | Role |
|------|------|
| `grammar.py` | The procedural language engine (roots, morphology, sandhi, renderers, compositional-holdout rule). Not shipped to solvers. |
| `make_raw.py` | Regenerates `raw/data.csv` deterministically (seed `20260701`). |
| `prepare.py` | Splits raw data into `public/` (train/test/sample_submission) and `private/` (answers). |
| `grade.py` | Scoring: `mean(0.6*exact_match + 0.4*chrF)`, maximize, range [0,1]. |
| `baseline.py` | Difficulty calibration (retrieval + IBM-1 statistical MT). |
| `dataset_description.md` | Dataset card. |
| `challenge_description.md` | The prompt shown to solvers. |
| `config.yaml` | Complexity / direction / score bounds. |
| `rosetta-forge-raw.zip` | The raw dataset (`data.csv`). |

## Reproduce
```bash
python3 make_raw.py   # -> raw/data.csv        (deterministic)
python3 prepare.py    # -> public/ and private/
python3 grade.py      # oracle sanity check == 1.0
python3 baseline.py   # difficulty calibration
```

## Reference scores
| System | Score |
|--------|-------|
| Retrieval (copy nearest train) | ~0.17 |
| IBM Model 1 + reorder | ~0.22 |
| Strong-inducer proxy (fails only the withheld interactions) | ~0.45 |
| Oracle (true grammar) | 1.00 |

- **Domain:** NLP (LLM fine-tuning / sequence-to-sequence).
- **License:** CC0 1.0 — fully synthetic, no third-party or personal data,
  free for commercial use.
- **Novelty:** the language is generated from scratch and is duplicate-proof;
  regenerating from a different seed yields a brand-new language.
