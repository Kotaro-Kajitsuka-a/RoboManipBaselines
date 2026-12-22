"""Evaluate long lifting rods I0 through I10 using the lifting success criteria."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from robo_manip_baselines.common import DataKey, RmbData
from robo_manip_baselines.misc.futureimagination.AnalyzeLiftingSuccess import (
    WORLD_PATTERN,
    calculate_tilt_deg,
    find_unique_rmb_files,
    get_output_dir,
    parse_args,
)
from robo_manip_baselines.misc.futureimagination.AnalyzeLiftingSuccess import (
    summarize_rows as summarize_lifting_rows,
)

OBJECT_PATTERN = re.compile(r"(?:WrenchPredObject|MujocoUR5eLiftingi_I)(\d+)")


def get_object_name(path: Path) -> str:
    object_names = {f"I{idx}" for idx in OBJECT_PATTERN.findall(str(path))}
    object_names.update(part for part in path.parts if re.fullmatch(r"I\d+", part))
    assert len(object_names) == 1, (path, object_names)
    return object_names.pop()


def get_group_name(path: Path) -> str:
    object_name = get_object_name(path)
    if "A_known_to_operator" in path.parts:
        return f"{object_name}_A"
    if "B_unknown_to_operator" in path.parts:
        return f"{object_name}_B"
    return object_name


HOLD_DURATION_S = 3.0


def first_hold(time, success_series):
    """Return the onset and confirmation time of the first continuous hold."""
    start = None
    for timestamp, successful in zip(time, success_series):
        if not successful:
            start = None
            continue
        if start is None:
            start = timestamp
        if timestamp - start >= HOLD_DURATION_S - 1e-9:
            return float(start - time[0]), float(timestamp - time[0])
    return None, None


def summarize_rows(rows):
    confirmed = [row["hold_confirmed_s"] for row in rows if row["hold_success"]]
    return {
        **summarize_lifting_rows(rows),
        "hold_success_count": len(confirmed),
        "hold_success_rate": len(confirmed) / len(rows),
        "median_hold_confirmed_s_among_successes": (
            float(np.median(confirmed)) if confirmed else None
        ),
    }


def analyze_episode(
    filename: str,
    lift_threshold_m: float,
    tilt_threshold_deg: float,
) -> dict:
    episode_path = Path(filename)
    world_match = WORLD_PATTERN.search(episode_path.name)
    assert world_match is not None, episode_path

    with RmbData(filename) as rmb_data:
        pose = np.asarray(rmb_data[DataKey.MEASURED_TBLOCK_POSE][:])
        time = np.asarray(rmb_data[DataKey.TIME][:], dtype=np.float64).reshape(-1)

    assert pose.ndim == 2 and pose.shape[1] == 7, (episode_path, pose.shape)
    assert len(pose) == len(time) and len(time) > 0, (
        episode_path,
        pose.shape,
        time.shape,
    )
    assert np.all(np.diff(time) >= 0.0), episode_path

    lift_m = pose[:, 2] - pose[0, 2]
    tilt_deg = calculate_tilt_deg(pose[:, 3:7])
    success_series = (lift_m >= lift_threshold_m) & (tilt_deg < tilt_threshold_deg)
    hold_start, hold_confirmed = first_hold(time, success_series)
    success_idxes = np.flatnonzero(success_series)
    success_once = len(success_idxes) > 0
    if success_once:
        first_success_time_s = float(time[success_idxes[0]] - time[0])
    else:
        first_success_time_s = None

    final_lift_m = float(lift_m[-1])
    final_tilt_deg = float(tilt_deg[-1])
    final_lift_success = final_lift_m >= lift_threshold_m
    final_tilt_success = final_tilt_deg < tilt_threshold_deg
    final_success = final_lift_success and final_tilt_success

    return {
        "group": get_group_name(episode_path),
        "world_idx": int(world_match.group(1)),
        "duration_s": float(time[-1] - time[0]),
        "final_lift_m": final_lift_m,
        "final_tilt_deg": final_tilt_deg,
        "final_lift_success": final_lift_success,
        "final_tilt_success": final_tilt_success,
        "success": final_success,
        "hold_success": hold_confirmed is not None,
        "hold_start_s": hold_start,
        "hold_confirmed_s": hold_confirmed,
        "success_once": success_once,
        "first_success_time_s": first_success_time_s,
        "episode_path": str(episode_path.resolve()),
    }


def main() -> None:
    args = parse_args()
    assert args.lift_threshold_m >= 0.0, args.lift_threshold_m
    assert 0.0 <= args.tilt_threshold_deg <= 90.0, args.tilt_threshold_deg
    output_dir = get_output_dir(args.dataset_paths, args.output_dir)

    filenames = find_unique_rmb_files(args.dataset_paths)
    if len(filenames) == 0:
        raise ValueError(f"No RMB episodes found: {args.dataset_paths}")
    if args.expected_episode_count is not None:
        assert len(filenames) == args.expected_episode_count, (
            len(filenames),
            args.expected_episode_count,
        )

    rows = [
        analyze_episode(
            filename,
            args.lift_threshold_m,
            args.tilt_threshold_deg,
        )
        for filename in filenames
    ]
    rows.sort(
        key=lambda row: (
            int(row["group"].split("_")[0][1:]),
            row["group"],
            row["world_idx"],
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{args.output_prefix}_per_episode.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    group_names = dict.fromkeys(row["group"] for row in rows)
    summary = {
        "success_criteria": {
            "final_lift_m_at_least": args.lift_threshold_m,
            "final_tilt_deg_less_than": args.tilt_threshold_deg,
            "continuous_hold_s_at_same_thresholds": HOLD_DURATION_S,
        },
        "dataset_paths": [str(path.resolve()) for path in args.dataset_paths],
        **summarize_rows(rows),
        "groups": {
            group: summarize_rows([row for row in rows if row["group"] == group])
            for group in group_names
        },
    }
    summary_path = output_dir / f"{args.output_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    final_failures = [row for row in rows if not row["success"]]
    if final_failures:
        print("Final-state failures:")
        for row in final_failures:
            print(
                f"  {row['group']} world{row['world_idx']}: "
                f"lift={100.0 * row['final_lift_m']:.2f} cm, "
                f"tilt={row['final_tilt_deg']:.2f} deg, "
                f"success_once={row['success_once']}"
            )
    print(csv_path.resolve())
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
