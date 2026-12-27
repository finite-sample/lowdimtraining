"""Validation-selected optimizers on the two wide UCI problems."""

import argparse
import csv
import hashlib
import io
import random
import subprocess
import time
import zipfile
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from pilot import STEPS, WARM
from pilot import fit as fit_static
from pilot import init, load_har, normalize
from refresh import train

ISOLET_SHA256 = (
    "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053"
)
MODES = ("warm_span", "full", "class_span", "wide_pca")


def fit(x, y, start, mode, seed, steps=STEPS, rate=0.1, momentum=0.0):
    if mode == "refresh":
        return train(x, y, start, steps, rate, momentum, WARM)
    return fit_static(x, y, start, mode, seed, steps, rate, momentum)[:3]


def load_isolet(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ISOLET_SHA256:
        raise ValueError("Unexpected ISOLET archive")
    with zipfile.ZipFile(path) as archive:

        def read(key):
            raw = subprocess.run(
                ["gzip", "-dc"],
                input=archive.read(f"isolet{key}.data.Z"),
                check=True,
                capture_output=True,
            ).stdout
            return np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.float32)

        train, test = read("1+2+3+4"), read("5")
    return train[:, :-1], test[:, :-1], train[:, -1] - 1, test[:, -1] - 1


def split(name, path):
    if name == "isolet":
        raw = load_isolet(path)
        # Groups 1 and 2 repeat each letter twice, group 3 cycles the alphabet.
        assert np.array_equal(
            raw[2][:3120], np.tile(np.repeat(np.arange(26), 2), 60)
        )
        assert np.array_equal(raw[2][3120:4680], np.tile(np.arange(26), 60))
        use = np.arange(len(raw[0])) < 4680
    else:
        raw = load_har(path)
        with zipfile.ZipFile(path) as outer:
            inner = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
        with zipfile.ZipFile(inner) as archive:
            ids = np.loadtxt(
                io.BytesIO(
                    archive.read("UCI HAR Dataset/train/subject_train.txt")
                )
            )
        use = ~np.isin(ids, np.unique(ids)[-5:])
    x, _, y, _ = raw
    tuning = normalize(x[use], x[~use], y[use], y[~use])
    return tuning, normalize(*raw)


def evaluate(fitted, x, y):
    w, h, b = fitted
    scores = (x @ w).tanh() @ h + b
    loss = cross_entropy(scores, y).item()
    if not np.isfinite(loss):
        raise ValueError("Nonfinite cross-entropy")
    return loss, (scores.argmax(1) == y).float().mean().item()


def run(name, data, seed, writer, out, modes, rates):
    tuning, (x, y, test, target) = data
    a, b, val, labels = tuning
    start = init(x.shape[1], int(y.max()) + 1, seed)
    rng = random.Random(seed)
    timing = {m: [] for m in modes}
    for _ in range(3):
        for mode in rng.sample(modes, len(modes)):
            tic = time.perf_counter()
            fit(x, y, start, mode, seed, momentum=0.9)
            timing[mode].append(time.perf_counter() - tic)
    times = {m: np.median(t) for m, t in timing.items()}
    choices = {}
    for arm in (*modes, "full80"):
        mode = "full" if arm == "full80" else arm
        # Calibrate from end-to-end training times measured on this split.
        steps = (
            STEPS
            if arm == "full80"
            else max(WARM + 1, round(STEPS * times[modes[0]] / times[mode]))
        )
        trial = []
        tic = time.perf_counter()
        for rate, momentum in product(rates, (0.0, 0.9)):
            model = fit(a, b, start, mode, seed, steps, rate, momentum)
            trial.append((evaluate(model, val, labels)[0], rate, momentum))
        tune_time = time.perf_counter() - tic
        v, rate, momentum = min(trial)
        choices[arm] = mode, steps, rate, momentum, v, tune_time
    for block in range(3):
        for arm in rng.sample(list(choices), len(choices)):
            mode, steps, rate, momentum, v, tune_time = choices[arm]
            tic = time.perf_counter()
            model = fit(x, y, start, mode, seed, steps, rate, momentum)
            elapsed = time.perf_counter() - tic
            loss, acc = evaluate(model, test, target)
            writer.writerow(
                [
                    name,
                    seed,
                    block,
                    arm,
                    steps,
                    rate,
                    momentum,
                    v,
                    tune_time,
                    elapsed,
                    loss,
                    acc,
                    times[mode],
                ]
            )
            out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("isolet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--wider", action="store_true")
    args = parser.parse_args()
    if args.wider and not args.refresh:
        parser.error("--wider is part of the refresh study")
    rates = (0.1, 0.3, 1.0, 3.0) if args.wider else (0.1, 0.3)
    first = 15 if args.wider else 10 if args.refresh else 5
    modes = ("refresh", "full", "warm_span") if args.refresh else MODES
    torch.set_num_threads(1)
    datasets = {
        name: split(name, getattr(args, name)) for name in ("har", "isolet")
    }
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "data",
                "seed",
                "block",
                "method",
                "steps",
                "rate",
                "momentum",
                "validation_loss",
                "tuning_seconds",
                "seconds",
                "loss",
                "accuracy",
                "calibration_seconds",
            ]
        )
        for name, data in datasets.items():
            for seed in range(first, first + 5):
                print(name, seed, flush=True)
                run(name, data, seed, writer, out, modes, rates)


if __name__ == "__main__":
    main()
