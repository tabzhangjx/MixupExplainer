"""Read the bundled JSON configs and dispatch training or replication."""

import json
import random
from types import SimpleNamespace

from ExplanationEvaluation.paths import OUTPUT_ROOT, PACKAGE

METHOD_CODES = {
    "gnnexplainer": "GNN",
    "pgexplainer": "PG",
    "mixupgnnexplainer": "MIXGNN",
    "mixuppgexplainer": "MIXPG",
    "mixupsftgnnexplainer": "MIXSFTGNN",
    "mixupsftpgexplainer": "MIXSFTPGE",
}


def settings(args):
    directory = PACKAGE / "configs" / "replication"
    if args.action == "train":
        path = directory / "models" / f"model_gnn_{args.dataset}.json"
        options = json.loads(path.read_text())["model"]
        if args.seed is not None:
            options["seed"] = args.seed
    else:
        path = directory / "explainers" / args.explainer / f"{args.dataset}.json"
        options = json.loads(path.read_text())["explainer"]
        actual = options["explainer"]
        if actual != METHOD_CODES[args.explainer]:
            raise ValueError(
                f"{args.explainer} on {args.dataset} would load {actual} from {path.name}. "
                "Select a matching dataset and method from the README."
            )
        options.update(yita=args.yita, limit=args.limit, checkpoint=args.checkpoint)
        if args.seeds:
            options["seeds"] = args.seeds
    if args.epochs is not None:
        options["epochs"] = args.epochs
    return dict(options, action=args.action, config=str(path), output=str(OUTPUT_ROOT))


def run(settings):
    config = SimpleNamespace(**settings)
    if config.action == "train":
        import numpy as np
        import torch
        from ExplanationEvaluation.tasks.training import train_graph, train_node

        random.seed(config.seed)
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        trainer = train_node if config.dataset.startswith("syn") else train_graph
        return trainer(config.dataset, config.paper, config)
    from ExplanationEvaluation.tasks.replication import replication

    return replication(config, limit=config.limit, results_store=config.limit is None)
