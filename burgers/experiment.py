"""Seeded training, autoregressive evaluation and reference checkpoint loading."""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .model import MODES, WaveOperator
from .solver import COARSE, FINE, HORIZON, NU, ROLLOUT, step, trajectories

STEPS, BATCH, TRAIN_SEED, TEST_SEED = 800, 32, 41, 1901
TRAIN_FIELDS, TEST_FIELDS = 320, 128
REFERENCE = Path(__file__).resolve().parents[1] / "results" / "reference.json"


def load_model(path=REFERENCE):
    artifact = json.loads(path.read_text())
    model = WaveOperator()
    model.load_state_dict({key: torch.tensor(value) for key, value in artifact["weights"].items()})
    return model.eval(), artifact


def train():
    torch.manual_seed(TRAIN_SEED)
    data = trajectories(TRAIN_SEED, TRAIN_FIELDS)
    inputs = torch.tensor(data[:, :-1].reshape(-1, COARSE))
    targets = torch.tensor(data[:, 1:].reshape(-1, COARSE))
    model = WaveOperator()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    for i in range(STEPS):
        if i == 600:
            for group in optimizer.param_groups:
                group['lr'] = .001
        ids = torch.randint(len(inputs), (BATCH,))
        loss = ((model(inputs[ids]) - targets[ids]) / HORIZON).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.inference_mode()
def forecasts(model):
    """Return test arrays indexed by initial condition, forecast step and cell."""
    reference = trajectories(TEST_SEED, TEST_FIELDS)
    initial = reference[:, 0].copy()
    learned = [initial]
    coarse = [initial]
    for _ in range(ROLLOUT):
        learned.append(model(torch.from_numpy(learned[-1])).numpy())
        coarse.append(step(coarse[-1], 5))
    return reference, np.stack(learned, axis=1), np.stack(coarse, axis=1)


def errors(reference, prediction):
    return np.linalg.norm(prediction - reference, axis=-1) / np.linalg.norm(reference, axis=-1)


def benchmark(reference, learned, coarse):
    initial = reference[:, 0]
    return [
        {"steps": i,
         "operator": float(errors(reference[:, i], learned[:, i]).mean()),
         "coarse": float(errors(reference[:, i], coarse[:, i]).mean()),
         "persistence": float(errors(reference[:, i], initial).mean())}
        for i in range(1, ROLLOUT + 1)
    ]


def save_checkpoint(path, model, rows):
    artifact = {
        "grid": COARSE, "fine": FINE, "modes": MODES, "nu": NU, "dt": HORIZON,
        "trainSeed": TRAIN_SEED, "testSeed": TEST_SEED,
        "trainFields": TRAIN_FIELDS, "testFields": TEST_FIELDS,
        "steps": STEPS, "batch": BATCH, "benchmark": rows,
        "parameters": sum(p.numel() for p in model.parameters()),
        "weights": {name: tensor.tolist() for name, tensor in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, separators=(",", ":")) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(rows, expected):
    if len(rows) != len(expected):
        raise ValueError("Checkpoint contains a different number of forecast steps.")
    for actual, saved in zip(rows, expected):
        if actual["steps"] != saved["steps"]:
            raise ValueError("Forecast steps differ from the checkpoint.")
        for method in ("operator", "coarse", "persistence"):
            np.testing.assert_allclose(actual[method], saved[method], rtol=1e-5, atol=1e-7,
                                       err_msg=f"{method} at step {actual['steps']}")
