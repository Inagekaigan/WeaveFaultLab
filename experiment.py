"""Train and evaluate the WeaveFaultLab procedural benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

SIZE = 48
SPLITS = {"train": 1, "val": 2, "test": 3}


def example(split, index, shifted=False, data_seed=2026):
    rng = np.random.default_rng(np.random.SeedSequence([data_seed, SPLITS[split], index]))
    y, x = np.indices((SIZE, SIZE))
    pitch = int(rng.integers(4, 8))
    warp = (x + rng.integers(pitch)) % pitch < 2
    weft = (y + rng.integers(pitch)) % pitch < 2
    left, top = rng.integers(4, 22, 2)
    region = (x >= left) & (x < left + 18) & (y >= top) & (y < top + 16)
    target = warp & region & ~weft
    image = 0.14 + 0.36 * (warp & ~target) + 0.27 * weft
    image += rng.normal(0, 0.025, image.shape)
    if shifted:
        image *= 0.48 + 0.45 * x / (SIZE - 1)
    inputs = torch.from_numpy(np.clip(image, 0, 1).astype("float32"))[None]
    return inputs, torch.from_numpy(target.astype("float32"))[None]


class Scenes(Dataset):
    def __init__(self, split, length, shifted, data_seed):
        self.split, self.length = split, length
        self.shifted, self.data_seed = shifted, data_seed

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return example(self.split, index, self.shifted, self.data_seed)


def model():
    return nn.Sequential(
        nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(),
        nn.Conv2d(24, 32, 3, padding=1), nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=2, dilation=2), nn.ReLU(),
        nn.Conv2d(32, 1, 1),
    )


def per_scene_error(output, targets):
    a, b = output > 0, targets.bool()
    intersection = (a & b).flatten(1).sum(1)
    union = (a | b).flatten(1).sum(1)
    return 1 - intersection / union.clamp(min=1)


@torch.inference_mode()
def evaluate(net, loader, device):
    net.eval()
    errors, references = [], []
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        errors.extend(per_scene_error(net(inputs), targets).tolist())
        references.extend((torch.ones(len(inputs), device=inputs.device)).tolist())
    return np.asarray(errors), np.asarray(references)


def summarize(clean, shifted, seed):
    differences = shifted - clean
    rng = np.random.default_rng(seed)
    means = [rng.choice(differences, len(differences), replace=True).mean() for _ in range(1000)]
    return {"clean": float(clean.mean()), "shifted": float(shifted.mean()),
            "shifted_minus_clean": float(differences.mean()),
            "paired_ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New run directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--eval-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42, help="Model initialization and shuffle seed")
    parser.add_argument("--data-seed", type=int, default=2026)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.train_size, args.batch_size) < 1 or args.eval_size < 2:
        parser.error("Use positive training settings and at least two evaluation scenes")
    if min(args.seed, args.data_seed) < 0:
        parser.error("Seeds must be nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    net = model().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(12.0, device=args.device))
    def loader(split, shifted=False):
        length = args.train_size if split == "train" else args.eval_size
        return DataLoader(Scenes(split, length, shifted, args.data_seed),
                          batch_size=args.batch_size, shuffle=split == "train")
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs+1):
        net.train()
        for inputs, targets in loader("train"):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(inputs.to(args.device)), targets.to(args.device))
            loss.backward()
            opt.step()
        validation, _ = evaluate(net, loader("val"), args.device)
        error = float(validation.mean())
        history.append(error)
        if error < best:
            best = error
            torch.save(net.state_dict(), args.out / "best.pt")
            best_epoch = epoch
    net.load_state_dict(torch.load(args.out / "best.pt", weights_only=True, map_location=args.device))
    clean, clean_ref = evaluate(net, loader("test"), args.device)
    shifted, shifted_ref = evaluate(net, loader("test", True), args.device)
    report = {"metric": "one minus mask IoU", "best_epoch": best_epoch,
              "validation_history": history, "model": summarize(clean, shifted, args.seed),
              "reference": summarize(clean_ref, shifted_ref, args.seed),
              "torch": str(torch.__version__), "numpy": np.__version__,
              "settings": {k: v for k, v in vars(args).items() if k != "out"}}
    np.savetxt(args.out / "paired.csv", np.column_stack([np.arange(len(clean)), clean, shifted,
               clean_ref, shifted_ref]), delimiter=",", comments="",
               header="scene,clean_error,shifted_error,reference_clean,reference_shifted")
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["model"], indent=2))


if __name__ == "__main__":
    main()

