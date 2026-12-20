"""Translate legacy [DATASET [gnn]] to the training CLI."""

import sys

from experiments.cli import main


def translate(argv):
    if not argv:
        return ["--dataset", "bashapes"]
    if argv[0].startswith("-"):
        return argv
    dataset = "ba2motifs" if argv[0] == "ba2motif" else argv[0]
    rest = argv[2:] if len(argv) > 1 and argv[1].lower() == "gnn" else argv[1:]
    return ["--dataset", dataset, *rest]


if __name__ == "__main__":
    main(["train", *translate(sys.argv[1:])])
