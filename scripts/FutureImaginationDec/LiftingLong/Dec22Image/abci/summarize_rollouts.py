"""Compare the four Dec22Image rollout summaries."""

import argparse
import json
from pathlib import Path

METHODS = ("baseline", "baseline_16obs", "state_constant", "image_constant")
OBJECTS = {"All": range(11), "Seen": range(5), "Unseen": range(5, 11)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()

    lines = ["Method             Objects  Trials   3s Hold SR   Final SR"]
    for method in METHODS:
        path = args.results / method / "lifting_success_summary.json"
        groups = json.loads(path.read_text())["groups"]
        for label, ids in OBJECTS.items():
            rows = [groups[f"I{i}"] for i in ids]
            if any(row["total"] != 15 for row in rows):
                raise ValueError(f"Expected 15 trials per object for {method}")

            total = sum(row["total"] for row in rows)
            hold_sr = sum(row["hold_success_count"] for row in rows) / total
            final_sr = sum(row["success"] for row in rows) / total
            lines.append(
                f"{method:<18} {label:<8} {total:>6} {hold_sr:>12.2%} {final_sr:>10.2%}"
            )

    report = "\n".join(lines) + "\n"
    (args.results / "summary.txt").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
