"""Collect shuffled, operator-blind Teleop trials for the seen long lifting rods."""

import argparse
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "robo_manip_baselines" / "dataset"
SEEN_OBJECT_IDS = (0, 1, 2, 3, 4)
TRAINING_TRIALS_PER_OBJECT = 15
VALIDATION_TRIALS_PER_OBJECT = 5
VALIDATION_WORLD_SUFFIX_START = 50


def create_trials():
    assert 0 <= TRAINING_TRIALS_PER_OBJECT <= VALIDATION_WORLD_SUFFIX_START
    assert 0 <= VALIDATION_TRIALS_PER_OBJECT <= 100 - VALIDATION_WORLD_SUFFIX_START
    trials = []
    for object_id in SEEN_OBJECT_IDS:
        base = 100 * object_id
        for offset in range(TRAINING_TRIALS_PER_OBJECT):
            trials.append(("training", object_id, base + offset))
        for offset in range(VALIDATION_TRIALS_PER_OBJECT):
            trials.append(
                ("validation", object_id, base + VALIDATION_WORLD_SUFFIX_START + offset)
            )
    random.shuffle(trials)
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_device", choices=("spacemouse", "keyboard"), default="spacemouse"
    )
    args = parser.parse_args()

    dataset_dir = DATASET_DIR / "DatasetMujocoUR5eLiftingiLong"
    log_dir = DATASET_DIR / "blind_teleop_lifting_long_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    trials = create_trials()

    with (log_dir / f"session_{session}.log").open("x") as log:
        print(f"seen_object_ids={SEEN_OBJECT_IDS}", file=log)
        for index, (split, object_id, world_idx) in enumerate(trials, 1):
            env_name = f"MujocoUR5eLiftingi_I{object_id}_long"
            demo_name = f"WrenchPredObject{object_id}"
            destination = dataset_dir / split / demo_name
            episode_pattern = f"{demo_name}_world{world_idx}_*.rmb"
            if any(destination.glob(episode_pattern)):
                continue

            print(f"[{index}/{len(trials)}] Start the next trial.", flush=True)
            print(
                f"trial={index} split={split} env={env_name} world_idx={world_idx}",
                file=log,
                flush=True,
            )
            run_pattern = f"{demo_name}_*"
            before = set(DATASET_DIR.glob(run_pattern))
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "robo_manip_baselines/bin/Teleop.py"),
                    env_name,
                    "--demo_name",
                    demo_name,
                    "--world_idx_list",
                    str(world_idx),
                    "--input_device",
                    args.input_device,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            if result.returncode:
                raise SystemExit(
                    f"Teleop exited with code {result.returncode}. See {log.name}"
                )

            episodes = sorted(
                episode
                for run in set(DATASET_DIR.glob(run_pattern)) - before
                for episode in run.glob(episode_pattern)
            )
            if not episodes:
                print("Stopped without saving this trial.")
                return
            destination.mkdir(parents=True, exist_ok=True)
            for episode in episodes:
                target = destination / episode.name
                if target.exists():
                    raise FileExistsError(target)
                episode.rename(target)
                print(f"saved={target}", file=log, flush=True)
            for run in {episode.parent for episode in episodes}:
                if not any(run.iterdir()):
                    run.rmdir()
    print(f"Finished. Dataset: {dataset_dir}")


if __name__ == "__main__":
    main()
