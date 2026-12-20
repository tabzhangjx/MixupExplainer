"""Parse command-line options without loading the numerical stack."""

import argparse
import json
import math
import sys

DATASETS = ("bashapes", "bacommunity", "treecycles", "treegrids", "ba2motifs", "mutag")
METHODS = (
    "gnnexplainer",
    "pgexplainer",
    "mixupgnnexplainer",
    "mixuppgexplainer",
    "mixupsftgnnexplainer",
    "mixupsftpgexplainer",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MixupExplainer experiments")
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "explain"):
        p = commands.add_parser(
            action, help="Train a predictor" if action == "train" else "Evaluate explanations"
        )
        p.add_argument("--dataset", choices=DATASETS, default="ba2motifs")
        p.add_argument("--epochs", type=int, help="Override the number of training epochs")
        p.add_argument("--dry-run", action="store_true", help="Print settings without loading data")
        if action == "train":
            p.add_argument("--seed", type=int, default=None)
            continue
        p.add_argument("--seeds", type=int, nargs="+", help="One or more explainer seeds")
        p.add_argument("--explainer", choices=METHODS, default="mixuppgexplainer")
        p.add_argument(
            "--checkpoint", help="Override the bundled predictor with a local best_model file"
        )
        p.add_argument("--yita", type=float, default=5)
        p.add_argument("--limit", type=int, help="Debug on the first N targets (minimum 2)")
    args = parser.parse_args(argv)
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    seeds = args.seeds if args.action == "explain" else [args.seed]
    if any(s is not None and not 0 <= s < 2**32 for s in seeds or []):
        parser.error("Seeds must be unsigned 32-bit integers")
    if getattr(args, "limit", None) is not None and args.limit < 2:
        parser.error("--limit must be at least 2 for graph mixing")
    if args.action == "explain" and (not math.isfinite(args.yita) or args.yita < 0):
        parser.error("--yita must be finite and non-negative")
    if seeds and len(set(seeds)) != len(seeds):
        parser.error("Supply distinct seeds so that each run has its own results")
    return args


def main(argv=None):
    from .runner import run, settings

    args = parse_args(argv)
    try:
        config = settings(args)
    except ValueError as exc:
        sys.exit(str(exc))
    print(json.dumps(config, indent=2))
    if args.dry_run:
        return
    try:
        result = run(config)
    except (FileNotFoundError, ModuleNotFoundError) as exc:
        sys.exit(f"{exc}\nSee README.md for dependencies, data and checkpoint layout.")
    if result is not None:
        print(result)
