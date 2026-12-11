#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay the golden set and verify that the frozen checkpoint reproduces it.

What this checks
----------------
1. For every molecule, the predicted probability for each of its recorded
   endpoints matches the archived value within TOL.
2. The binary decision (prob >= THRESHOLD) matches the archived decision.
3. The archived evidence records are present for every molecule.

What this does not do
---------------------
The three-model panel is not called. Its ballots are archived and replayed,
because hosted models are not reproducible across versions. This script tests
the deterministic part of the pipeline: features, weights, and the decision rule.

Usage
-----
    python run_golden.py
    python run_golden.py --verbose
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

THRESHOLD = 0.5
TOL = 1e-4
TASKS = ["Fish", "Daphnia", "Algae", "Bird", "Water_Soluble", "Bee",
         "T_pyriformis", "Degradable", "Persistence", "Bioaccumulation", "Koc"]


def load_fixture():
    pairs = pd.read_csv(os.path.join(HERE, "data", "golden_99.csv"), encoding="utf-8-sig")
    with open(os.path.join(HERE, "data", "evidence.jsonl"), encoding="utf-8") as fh:
        evidence = {}
        for line in fh:
            r = json.loads(line)
            evidence[r["smiles"]] = r
    with open(os.path.join(HERE, "expected", "summary.json"), encoding="utf-8") as fh:
        summary = json.load(fh)
    return pairs, evidence, summary


def build_predictor():
    from inference import RiskPredictor
    idf = np.load(os.path.join(HERE, "idf_vector.npy"))
    return RiskPredictor(
        model_path=os.path.join(HERE, "checkpoints", "full_pretrain_cgc_pcgrad_best.pt"),
        pca_path=os.path.join(HERE, "pca_model.pth"),
        desc_stats_path=os.path.join(HERE, "desc_stats.pth"),
        idf_vector=idf,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pairs, evidence, summary = load_fixture()
    print(f"golden set: {len(pairs)} pairs over {pairs['canon'].nunique()} molecules")
    print(f"archived panel accuracy {summary['panel_accuracy']:.4f} | "
          f"predictor accuracy {summary['base_accuracy']:.4f}")

    predictor = build_predictor()

    mols = sorted(pairs["smiles"].unique())
    probs = {}
    for i, s in enumerate(mols, 1):
        probs[s] = dict(zip(TASKS, [float(x) for x in predictor.predict(s)["probs"]]))
        if i % 10 == 0 or i == len(mols):
            print(f"  predicted {i}/{len(mols)}", flush=True)

    prob_bad, dec_bad, ev_missing = [], [], []
    for _, r in pairs.iterrows():
        got = probs[r["smiles"]][r["endpoint"]]
        if abs(got - float(r["prob"])) > TOL:
            prob_bad.append((r["pair_id"], r["endpoint"], float(r["prob"]), got))
        if int(got >= THRESHOLD) != int(r["base_pred"]):
            dec_bad.append((r["pair_id"], r["endpoint"]))
        if r["smiles"] not in evidence:
            ev_missing.append(r["smiles"])

    n = len(pairs)
    correct = int(sum(int(probs[r["smiles"]][r["endpoint"]] >= THRESHOLD) == int(r["label"])
                      for _, r in pairs.iterrows()))

    print("\n--- results ---")
    print(f"probability mismatches : {len(prob_bad)} / {n}")
    print(f"decision mismatches    : {len(dec_bad)} / {n}")
    print(f"molecules without archived evidence: {len(set(ev_missing))}")
    print(f"reproduced accuracy    : {correct}/{n} = {correct / n:.4f} "
          f"(expected {summary['base_accuracy']:.4f})")

    if args.verbose:
        for row in prob_bad[:10]:
            print(f"  prob mismatch {row[0]} {row[1]}: expected {row[2]:.6f} got {row[3]:.6f}")
        for row in dec_bad[:10]:
            print(f"  decision mismatch {row[0]} {row[1]}")

    ok = not prob_bad and not dec_bad and not ev_missing and correct == summary["base_correct"]
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
