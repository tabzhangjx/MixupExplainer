"""Legacy dataset and method codes, in the order listed in experiments.cli."""

import sys

from experiments.cli import DATASETS, METHODS, main


def translate(argv):
    if not argv or argv[0].startswith("-"):
        return argv
    if len(argv) < 2 or any(x not in {"1", "2", "3", "4", "5", "6"} for x in argv[:2]):
        raise SystemExit("Expected DATASET_ID METHOD_ID, both from 1 through 6")
    return [
        "--dataset",
        DATASETS[int(argv[0]) - 1],
        "--explainer",
        METHODS[int(argv[1]) - 1],
        *argv[2:],
    ]


if __name__ == "__main__":
    main(["explain", *translate(sys.argv[1:])])
