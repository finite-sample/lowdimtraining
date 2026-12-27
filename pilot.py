"""Compare first-layer updates on fixed inputs. See README for the protocol."""

import argparse
import csv
import hashlib
import io
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.utils.extmath import randomized_svd
from torch.nn.functional import cross_entropy

HAR_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
METHODS = (
    "full",
    "half",
    "freeze",
    "random",
    "pca",
    "secant",
    "gradient",
    "warm_span",
    "wide_pca",
    "wide_random",
    "class_span",
)
WARM, STEPS, WIDTH, RATE = 10, 80, 32, 0.1


def load_har(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HAR_SHA256:
        raise ValueError("Unexpected UCI HAR archive")
    with zipfile.ZipFile(path) as archive:
        inner = io.BytesIO(archive.read("UCI HAR Dataset.zip"))
    with zipfile.ZipFile(inner) as dataset:

        def read(split, field):
            name = f"UCI HAR Dataset/{split}/{field}_{split}.txt"
            return np.loadtxt(io.BytesIO(dataset.read(name)), dtype=np.float32)

        return (
            read("train", "X"),
            read("test", "X"),
            read("train", "y") - 1,
            read("test", "y") - 1,
        )


def data(name, seed, har):
    if name == "har":
        train, test, y, target = har
    else:
        loader = load_breast_cancer if name == "breast" else load_digits
        features, labels = loader(return_X_y=True)
        train, test, y, target = train_test_split(
            features, labels, stratify=labels, random_state=seed, test_size=0.2
        )
        if name == "quadratic":
            poly = PolynomialFeatures(2, include_bias=False)
            train = poly.fit_transform(train)
            test = poly.transform(test)
    return normalize(train, test, y, target)


def normalize(train, test, y, target):
    scale = StandardScaler().fit(train)

    def features(x):
        # Keep the average training row norm comparable across widths.
        z = scale.transform(x) * (8 / math.sqrt(x.shape[1]))
        return torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))

    return (
        features(train),
        torch.as_tensor(y, dtype=torch.long),
        features(test),
        torch.as_tensor(target, dtype=torch.long),
    )


def init(d, classes, seed):
    rng = torch.Generator().manual_seed(seed)
    return (
        torch.randn(d, WIDTH, generator=rng) / 8,
        torch.randn(WIDTH, classes, generator=rng) / math.sqrt(WIDTH),
        torch.zeros(classes),
    )


def cache(x, weight, initial, history, method, seed, y, classes):
    """Return the anchor, cached responses, directions and coordinates."""
    anchor = x @ weight
    if method == "freeze":
        return anchor, None, None, None
    if method in ("warm_span", "class_span", "wide_random"):
        if method == "warm_span":
            span = weight - initial
        elif method == "wide_random":
            rng = torch.Generator().manual_seed(10000 + seed)
            span = torch.randn(weight.shape, generator=rng, dtype=x.dtype)
        else:
            # One class sum is redundant for centered inputs.
            labels = torch.nn.functional.one_hot(y, classes).to(x.dtype)
            span = x.T @ labels[:, :-1]
        directions = torch.linalg.qr(span).Q
        return (
            anchor,
            x @ directions,
            directions,
            x.new_zeros(directions.size(1), WIDTH),
        )
    if method in ("pca", "wide_pca"):
        rank = 2 if method == "pca" else min(WIDTH, x.shape[1])
        _, _, vt = randomized_svd(
            x.numpy(), n_components=rank, n_iter=3, random_state=seed
        )
        directions = torch.from_numpy(vt.copy()).T
        return anchor, x @ directions, directions, x.new_zeros(rank, WIDTH)

    if method == "gradient":
        gradients = torch.stack(history).flatten(1)
        directions = (
            torch.linalg.svd(gradients, full_matrices=False).Vh[:2].clone()
        )
    elif method == "secant":
        change = (weight - initial).flatten()
        norm = change.norm()
        if norm == 0:
            raise ValueError("Warm-up yielded no displacement")
        directions = (change / norm).unsqueeze(0)
    elif method == "random":
        rng = torch.Generator().manual_seed(10000 + seed)
        vectors = torch.randn(weight.numel(), 2, generator=rng, dtype=x.dtype)
        directions = torch.linalg.qr(vectors).Q.T.contiguous()
    else:
        raise ValueError(method)

    responses = torch.stack(
        [(x @ b.view_as(weight)).flatten() for b in directions], dim=1
    )
    return anchor, responses, directions, x.new_zeros(len(directions))


def activate(anchor, responses, coef):
    if coef is None:
        return anchor
    if coef.ndim == 2:
        return torch.addmm(anchor, responses, coef)
    return anchor + (responses @ coef).view_as(anchor)


def fold(weight, directions, coef):
    if coef is None:
        return weight
    if coef.ndim == 2:
        return weight + directions @ coef
    return weight + (coef @ directions).view_as(weight)


def fit(x, y, start, method, seed, steps=STEPS, rate=RATE, momentum=0.0):
    """Full-batch gradient descent. Only the first layer changes form."""
    weight, head, bias = [t.clone().requires_grad_() for t in start]
    history = []
    if method == "half":
        steps = STEPS // 2
    cached = method not in ("full", "half")
    trainable = (weight, head, bias)
    velocity = None
    if cached and steps <= WARM:
        raise ValueError("Cached training needs a post-warm-up step")
    extra_bytes = 0
    for step in range(steps):
        if step == WARM and cached:
            with torch.no_grad():
                anchor, responses, directions, coef = cache(
                    x,
                    weight,
                    start[0],
                    history,
                    method,
                    seed,
                    y,
                    head.shape[1],
                )
                history.clear()
                if velocity is not None:
                    old, *velocity = velocity
                    if coef is not None:
                        if coef.ndim == 2:
                            velocity.append(directions.T @ old)
                        else:
                            velocity.append(directions @ old.flatten())
            trainable = (head, bias)
            extra_bytes = anchor.nbytes
            if coef is not None:
                trainable += (coef.requires_grad_(),)
                extra_bytes += (
                    responses.nbytes + directions.nbytes + coef.nbytes
                )
        if step >= WARM and cached:
            hidden = activate(anchor, responses, coef)
        else:
            hidden = x @ weight
        loss = cross_entropy(hidden.tanh() @ head + bias, y)
        grads = torch.autograd.grad(loss, trainable)
        if step < WARM and method == "gradient":
            history.append(grads[0])
        with torch.no_grad():
            if momentum:
                if velocity is None:
                    velocity = list(grads)
                else:
                    for v, g in zip(velocity, grads, strict=True):
                        v.mul_(momentum).add_(g)
                grads = velocity
            for param, grad in zip(trainable, grads, strict=True):
                param.add_(grad, alpha=-rate)
    with torch.no_grad():
        if cached:
            weight = fold(weight, directions, coef)
        return weight.detach(), head.detach(), bias.detach(), extra_bytes


def experiment(name, seed, har, writer, out, repeats):
    x, y, test, target = data(name, seed, har)
    start = init(x.shape[1], int(y.max()) + 1, seed)
    rng = random.Random(seed)
    # Calibrate to the cached method without consulting the test outcomes.
    times = {}
    for name_ in ("full", "warm_span"):
        trials = []
        for _ in range(3):
            tic = time.perf_counter()
            fit(x, y, start, name_, seed)
            trials.append(time.perf_counter() - tic)
        times[name_] = np.median(trials)
    budget = max(1, round(STEPS * times["warm_span"] / times["full"]))
    for block in range(repeats):
        for method in rng.sample((*METHODS, "matched"), len(METHODS) + 1):
            steps = budget if method == "matched" else STEPS
            train = "full" if method == "matched" else method
            tic = time.perf_counter()
            w, h, b, memory = fit(x, y, start, train, seed, steps)
            elapsed = time.perf_counter() - tic
            scores = (test @ w).tanh() @ h + b
            loss = cross_entropy(scores, target).item()
            acc = (scores.argmax(1) == target).float().mean().item()
            if not math.isfinite(loss):
                raise ValueError((name, seed, method, loss))
            writer.writerow(
                [
                    name,
                    seed,
                    block,
                    method,
                    elapsed,
                    loss,
                    acc,
                    memory,
                    STEPS // 2 if method == "half" else steps,
                ]
            )
            out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    har = load_har(args.har)
    # Initialize backend kernels before starting the clock.
    x, y, _, _ = data("breast", 100, har)
    for method in METHODS:
        fit(x, y, init(x.shape[1], 2, 100), method, 100)
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "data",
                "seed",
                "block",
                "method",
                "seconds",
                "loss",
                "accuracy",
                "cache_bytes",
                "steps",
            ]
        )
        for name in ("breast", "digits", "quadratic", "har"):
            for seed in range(args.seeds):
                print(name, seed, flush=True)
                experiment(name, seed, har, writer, out, args.repeats)


if __name__ == "__main__":
    main()
