"""Compare fits after grouping timing runs by initialization."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def summarize(path):
    rows = defaultdict(list)
    with path.open() as src:
        for row in csv.DictReader(src):
            rows[row["data"], row["method"], row["seed"]].append(row)
    groups = defaultdict(dict)
    for (dataset, method, seed), runs in rows.items():
        if sorted(r["block"] for r in runs) != ["0", "1", "2"]:
            raise ValueError(f"Incomplete repetitions for {dataset} {method}")
        seconds = median(float(r["seconds"]) for r in runs)
        row = runs[0]
        for col in ("loss", "accuracy", "steps"):
            if len({r[col] for r in runs}) != 1:
                raise ValueError(f"Repeats disagree for {dataset} {method}")
        groups[dataset, method][seed] = (
            seconds * 1000,
            (seconds + float(row.get("tuning_seconds", 0))) * 1000,
            float(row["loss"]),
            float(row["accuracy"]) * 100,
            int(row["steps"]),
        )
    print(path)
    print("data method fit_ms with_tuning_ms loss accuracy_pct steps wins")
    for (dataset, method), values in sorted(groups.items()):
        ref = groups[dataset, "full"]
        if values.keys() != ref.keys() or len(ref) != 5:
            raise ValueError(f"Unpaired seeds for {dataset} {method}")
        fit, total, loss, acc, steps = zip(*values.values(), strict=True)
        wins = sum(v[2] < ref[s][2] for s, v in values.items())
        tuned = f"{median(total):.1f}" if fit != total else "-"
        print(
            dataset,
            method,
            f"{median(fit):.1f}",
            tuned,
            f"{mean(loss):.5f}",
            f"{mean(acc):.3f}",
            median(steps),
            wins if method != "full" else "-",
        )


if __name__ == "__main__":
    for source in sys.argv[1:] or [
        "runs.csv",
        "check.csv",
        "refresh.csv",
        "wider.csv",
    ]:
        summarize(Path(source))
