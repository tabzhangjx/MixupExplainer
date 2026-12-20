from ExplanationEvaluation.explainers.GNNExplainer import (
    GNNExplainer,
    MixUpGNNExplainer,
    MixUpSFTGNNExplainer_no_dense,
)
from ExplanationEvaluation.explainers.PGExplainer import (
    MixUpPGExplainer,
    MixUpSFTPGExplainer,
    PGExplainer,
)
from ExplanationEvaluation.explainers.SelfExplainer import SelfExplainer

# The release uses the sparse SFT variant for MIXSFTGNN.
FACTORIES = {
    "PG": PGExplainer,
    "MIXPG": MixUpPGExplainer,
    "MIXSFTPGE": MixUpSFTPGExplainer,
    "GNN": GNNExplainer,
    "MIXGNN": MixUpGNNExplainer,
    "MIXSFTGNN": MixUpSFTGNNExplainer_no_dense,
    "SE": SelfExplainer,
}


def select_explainer(
    explainer, model, graphs, features, task, epochs, lr, reg_coefs, temp=None, sample_bias=None
):
    if explainer not in FACTORIES:
        raise ValueError(f"Unknown explainer {explainer!r}. Expected one of {list(FACTORIES)}")
    extra = {}
    if explainer in ("PG", "MIXPG", "MIXSFTPGE"):
        extra.update(temp=temp, sample_bias=sample_bias)
    return FACTORIES[explainer](
        model, graphs, features, task, epochs=epochs, lr=lr, reg_coefs=reg_coefs, **extra
    )
