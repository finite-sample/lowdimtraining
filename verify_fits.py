"""Replay recorded optimizer choices without recalibrating to a new CPU."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from optimizer_check import evaluate, fit, init, split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("isolet", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.results.open() as src:
        records = [r for r in csv.DictReader(src) if r["block"] == "0"]
    for name in ("har", "isolet"):
        tuning, (x, y, test, target) = split(name, getattr(args, name))
        a, b, validation, labels = tuning
        errors = []
        for row in records:
            if row["data"] != name:
                continue
            seed = int(row["seed"])
            params = (
                init(x.shape[1], int(y.max()) + 1, seed),
                row["method"].replace("full80", "full"),
                seed,
                int(row["steps"]),
                float(row["rate"]),
                float(row["momentum"]),
            )
            v = evaluate(fit(a, b, *params), validation, labels)[0]
            loss, acc = evaluate(fit(x, y, *params), test, target)
            expected = [
                float(row[key])
                for key in ("validation_loss", "loss", "accuracy")
            ]
            errors.append(np.max(np.abs(np.array([v, loss, acc]) - expected)))
        print(name, len(errors), "fits. Maximum absolute error", max(errors))
        np.testing.assert_allclose(errors, 0, atol=1e-6)


if __name__ == "__main__":
    main()
