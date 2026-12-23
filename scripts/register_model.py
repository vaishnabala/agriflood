"""Register the chosen model in the MLflow model registry (local sqlite backend, as in training).

Usage: uv run python scripts/register_model.py models/unet_late_hand_100.pt
Logs the weights as an MLflow model, attaches the saved test metrics and docs/MODEL_CARD.md, and
registers it as `agriflood-flood-unet-late`. The model card text is the source of truth for metrics.
"""

import json
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec

from agriflood.models.unet import N_S1, FloodNet

ROOT = Path(__file__).resolve().parents[1]
NAME = "agriflood-flood-unet-late"


def main(checkpoint: Path) -> None:
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = FloodNet(ck["kind"], len(ck["bands"]), ck["encoder"], pretrained=False)
    model.load_state_dict(ck["state"])
    model.eval()
    run_meta = json.loads(
        (ROOT / "data" / "catalog" / "runs" / f"{checkpoint.stem}.json").read_text("utf-8")
    )
    per_region = json.loads(
        (ROOT / "data" / "catalog" / "results_models_heldout.json").read_text("utf-8")
    )[checkpoint.stem]
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("agriflood-registry")
    with mlflow.start_run(run_name=f"register-{checkpoint.stem}") as run:
        params = {
            "kind": ck["kind"],
            "encoder": ck["encoder"],
            "s2_bands": ",".join(ck["bands"]),
            "seed": run_meta["seed"],
            "epochs": run_meta["epochs"],
            "labels": run_meta["labels"],
            "train_chips": run_meta["n_train"],
        }
        mlflow.log_params(params)
        mlflow.log_metrics({f"test_iou_{k}": v for k, v in per_region.items()})
        mlflow.log_artifact(str(ROOT / "docs" / "MODEL_CARD.md"))
        n_bands = N_S1 + len(ck["bands"])  # 2 SAR channels + the S2 bands in the checkpoint
        example = np.zeros((1, n_bands, 256, 256), dtype=np.float32)
        signature = ModelSignature(
            inputs=Schema([TensorSpec(np.dtype("float32"), (-1, n_bands, 256, 256))]),
            outputs=Schema([TensorSpec(np.dtype("float32"), (-1, 1, 256, 256))]),
        )
        info = mlflow.pytorch.log_model(
            model, name="model", registered_model_name=NAME, input_example=example,
            signature=signature,
        )  # fmt: skip
        print("run", run.info.run_id, "model uri", info.model_uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{NAME}'")
    print("registered versions:", [(v.name, v.version) for v in versions])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
