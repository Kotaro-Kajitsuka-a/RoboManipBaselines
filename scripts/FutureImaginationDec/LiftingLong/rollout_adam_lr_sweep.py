"""Run from the repository root with the trained state-based DPs."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

LRS = (
    "1e-4",
    "3.33333333e-4",
    "6.66666667e-4",
    "1e-3",
    "3.33333333e-3",
    "6.66666667e-3",
    "1e-2",
)
RESULTS = Path("robo_manip_baselines/dataset/tests/FutureImaginationDec/LiftingLong")


def rank_key(row):
    # More holds first, then earlier confirmation among successful trials.
    median = row["median_hold_confirmed_s_among_successes"]
    return (-row["hold_success_rate"], median if median is not None else float("inf"))


def summarize(model, results):
    ranked = sorted(results, key=lambda lr: rank_key(results[lr]))
    best = results[ranked[0]]
    winners = [lr for lr in ranked if rank_key(results[lr]) == rank_key(best)]
    lines = [
        f"{model.title()} WP4",
        "       Adam LR     3s hold     Rate   Median time    Final",
    ]
    for lr in ranked:
        row = results[lr]
        median = row["median_hold_confirmed_s_among_successes"]
        time = "-" if median is None else f"{median:.2f}s"
        count = f"{row['hold_success_count']}/{row['total']}"
        lines.append(
            f"{lr:>14} {count:>11} {row['hold_success_rate']:>8.2%}"
            f" {time:>13} {row['success_rate']:>8.2%}"
        )
    if best["hold_success_count"]:
        lines.append(
            f"Best Adam LR: {', '.join(winners)} ({best['hold_success_rate']:.2%} held)"
        )
    else:
        lines.append("Best Adam LR: undetermined (no successful holds)")
    return "\n".join(lines)


def main():
    sweep_dir = RESULTS / datetime.now().strftime("adam_lr_sweep_%Y%m%d_%H%M%S_%f")
    sweep_dir.mkdir(parents=True)
    print(f"Adam LR sweep results: {sweep_dir}", flush=True)
    results = {"state": {}, "image": {}}
    for index, lr in enumerate(LRS, start=1):
        for model, rows in results.items():
            print(f"{model.title()} WP4, Adam lr={lr}", flush=True)
            script = Path(__file__).parent / model / "rollout_constant.sh"
            output = sweep_dir / model / f"lr_{lr}"
            subprocess.run(["bash", script, lr, output], check=True)
            rows[lr] = json.loads((output / "lifting_success_summary.json").read_text())

        reports = [summarize(model, rows) for model, rows in results.items()]
        header = f"Completed {index}/{len(LRS)} learning rates"
        report = "\n\n".join([header, *reports])
        summary = sweep_dir / "summary.txt"
        summary.write_text(report + "\n")
        print(f"{report}\n{summary}", flush=True)


if __name__ == "__main__":
    main()
