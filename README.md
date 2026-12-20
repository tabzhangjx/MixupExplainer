<div align="center">

# MixupExplainer

**[MixupExplainer: Generalizing Explanations for Graph Neural Networks with Data Augmentation](https://doi.org/10.1145/3580305.3599435)**

Jiaxing Zhang · Dongsheng Luo · Hua Wei

<a href="https://doi.org/10.1145/3580305.3599435"><img alt="KDD 2023" src="https://img.shields.io/badge/KDD%202023-24466D"></a>
<a href="https://arxiv.org/abs/2307.07832"><img alt="arXiv 2307.07832" src="https://img.shields.io/badge/arXiv-2307.07832-B31B1B"></a>
<a href="#installation"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB"></a>
<a href="#installation"><img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C"></a>

<a href="https://doi.org/10.1145/3580305.3599435">Paper</a> · <a href="https://tabzhangjx.github.io/MixupExplainer/">Project page</a> · <a href="#quick-start">Quick start</a> · <a href="#experiments">Experiments</a> · <a href="#citation">Citation</a>

</div>

A subgraph alone can be very different from the graphs used to train a predictor. MixupExplainer combines candidate edges from a target with background structure from a second graph. The explainer learns which edges preserve the target prediction under mixing.

## Interactive project page

[Explore the method](https://tabzhangjx.github.io/MixupExplainer/#idea) · [Compare published results](https://tabzhangjx.github.io/MixupExplainer/#results) · [Build a command](https://tabzhangjx.github.io/MixupExplainer/#code) · [Download the comparison CSV](https://tabzhangjx.github.io/MixupExplainer/results.csv)

The [CPU check](https://tabzhangjx.github.io/MixupExplainer/cpu-check.csv) pairs seeds 7, 17 and 27 for one explainer epoch. It tests the code path independently of the published benchmark. After installing the dependencies, run the [check script](examples/project_check.py) from the repository root.

```bash
python examples/project_check.py
```

The command uses the bundled BA-2motifs predictor and its first 24 explanation targets.

The static site lives on the [gh-pages branch](https://github.com/tabzhangjx/MixupExplainer/tree/gh-pages).

## Installation

Run commands from the repository root. The CPU environment was tested with Python 3.12, PyTorch 2.5.1 and PyTorch Geometric 2.6.1.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then install the pinned dependencies.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Preview the resolved settings with `python run.py explain --dry-run`. Use `python run.py train --help` or `python run.py explain --help` for all options.

## Quick start

The repository includes [datasets](MixupExplainer/ExplanationEvaluation/datasets/) and [pretrained predictors](MixupExplainer/ExplanationEvaluation/models/pretrained/). Try four BA-2Motifs targets with one epoch and one seed.

```bash
python run.py explain --dataset ba2motifs --explainer mixuppgexplainer --epochs 1 --limit 4 --seeds 7
```

This prints edge ROC AUC and timing. `--limit` selects the first N targets and suppresses benchmark JSON output. Mixing needs at least two distinct targets.

## Data

The dataset names below map to the [released JSON configurations](MixupExplainer/ExplanationEvaluation/configs/replication/).

| ID | CLI name | Task | Internal key |
| --- | --- | --- | --- |
| 1 | `bashapes` | Node classification | `syn1` |
| 2 | `bacommunity` | Node classification | `syn2` |
| 3 | `treecycles` | Node classification | `syn3` |
| 4 | `treegrids` | Node classification | `syn4` |
| 5 | `ba2motifs` | Graph classification | `ba2` |
| 6 | `mutag` | Graph classification | `mutag` |

## Experiments

Compare two explainers using the same packaged predictor and seeds.

```bash
python run.py explain --dataset ba2motifs --explainer pgexplainer --seeds 0 1 2
python run.py explain --dataset ba2motifs --explainer mixuppgexplainer --seeds 0 1 2
```

| ID | `--explainer` | Matching released configurations |
| --- | --- | --- |
| 1 | `gnnexplainer` | All six datasets |
| 2 | `pgexplainer` | All six datasets |
| 3 | `mixupgnnexplainer` | `ba2motifs` |
| 4 | `mixuppgexplainer` | `ba2motifs` |
| 5 | `mixupsftgnnexplainer` | Four node datasets |
| 6 | `mixupsftpgexplainer` | All six datasets |

Some original JSON files select a different algorithm from the directory name. The runner rejects these pairs before training. The table describes configuration coverage. The CPU tests exercise a subset. For the SFT variants, `--yita` controls cross-graph connectivity. Omitting `--seeds` and `--epochs` uses the selected JSON defaults.

### Train your own predictor

```bash
python run.py train --dataset ba2motifs --seed 42
python run.py explain --dataset ba2motifs --explainer mixuppgexplainer --checkpoint outputs/checkpoints/GNN/ba2/best_model
```

Without `--checkpoint`, evaluation loads the packaged predictor. The legacy command `python experiment_replication.py 5 4` still selects BA-2Motifs and Mixup-PGExplainer from the `MixupExplainer/` subdirectory.

## Results and checkpoints

Full runs write `outputs/results/P_MIXPG_M_GNN_D_ba2_results.json` for the default configuration. It contains settings, predictor accuracies, mean AUC, its standard deviation and mean inference time in milliseconds per target. Timing excludes explainer preparation. The per-target time is averaged once across seeds.

Training writes `outputs/checkpoints/GNN/<internal-key>/best_model`. Set `XAIG_OUTPUT_DIR` to keep separate runs. An unrestricted run with the same method, predictor family and dataset reuses the same filename.

## Code map

| Module | Role |
| --- | --- |
| [`MixupExplainer/experiments/`](MixupExplainer/experiments/) | CLI settings and dispatch |
| [`MixupExplainer/ExplanationEvaluation/explainers/registry.py`](MixupExplainer/ExplanationEvaluation/explainers/registry.py) | Method codes and constructors |
| [`MixupExplainer/ExplanationEvaluation/explainers/mixup_pg.py`](MixupExplainer/ExplanationEvaluation/explainers/mixup_pg.py) | Mixup-PGExplainer |
| [`MixupExplainer/ExplanationEvaluation/explainers/mixup_gnn.py`](MixupExplainer/ExplanationEvaluation/explainers/mixup_gnn.py) | Mixup-GNNExplainer |
| [`MixupExplainer/ExplanationEvaluation/tasks/`](MixupExplainer/ExplanationEvaluation/tasks/) | Predictor training and explanation evaluation |

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite trains a node predictor on BA-Shapes, evaluates two graph explainers using bundled weights and checks that mismatched configurations fail early. These checks cover execution and numerical consistency. For benchmark results and the full protocol, see the [paper](https://doi.org/10.1145/3580305.3599435).

## Citation

If you use this work, please cite the paper.

```bibtex
@inproceedings{zhang2023mixupexplainer,
  title = {{MixupExplainer: Generalizing Explanations for Graph Neural Networks with Data Augmentation}},
  author = {Jiaxing Zhang and Dongsheng Luo and Hua Wei},
  year = {2023},
  booktitle = {Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  pages = {3286--3296},
  doi = {10.1145/3580305.3599435},
  url = {https://doi.org/10.1145/3580305.3599435}
}
```

## Acknowledgments

This implementation builds on [RE-ParameterizedExplainerForGraphNeuralNetworks](https://github.com/LarsHoldijk/RE-ParameterizedExplainerForGraphNeuralNetworks).
