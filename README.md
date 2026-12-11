# ERPI golden set

A 99-pair replay fixture for the ERPI predictor.

## What it contains

- `data/golden_99.csv` — 99 molecule–endpoint pairs (62 molecules): SMILES, endpoint, reference label, archived panel decision, archived predictor probability, archived predictor decision.
- `data/evidence.jsonl` — archived retrieval records for each molecule, two retrieval runs per molecule.
- `data/molecule_meta.json` — Mahalanobis distance, maximum uncertainty and trigger flag per molecule.
- `expected/summary.json` — counts, the decision threshold, the tolerance.
- `checkpoints/`, `pca_model.pth`, `desc_stats.pth`, `idf_vector.npy` — the frozen model artefacts.

71 of the 99 pairs carry a correct panel decision and 28 carry an incorrect one. Both are included on purpose: a fixture that only contains correct cases cannot detect a regression on the failure branch.

## What it checks

`run_golden.py` recomputes the predictor output for all 62 molecules and asserts that

1. every probability matches the archived value within `1e-4`,
2. every binary decision (`prob >= 0.5`) matches the archived decision,
3. every molecule has an archived evidence record.

It prints `PASS` or `FAIL` and returns a non-zero exit code on failure.

## What it does not do

The three-model panel is not called. Its ballots are archived and replayed, because hosted models change between versions and cannot be reproduced by pinning a name. This fixture tests the deterministic half of the pipeline — feature construction, weights, and the decision rule — not the language-model half.

The 99 pairs are a fixed sample, not a random one. Accuracy computed on them is a property of this sample and is reported only to confirm reproduction; it is not an estimate of model performance.

## Requirements

Python 3.10+, `pip install -r requirements.txt`. RDKit needs a wheel or conda build for your platform.

## Run

```
python run_golden.py
python run_golden.py --verbose
```

No API key is required.
