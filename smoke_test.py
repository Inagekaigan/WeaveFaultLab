"""Exercise the actual training CLI and the paired-scene contract on CPU."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from experiment import example


def main():
    clean, target = example("test", 0)
    shifted, paired_target = example("test", 0, True)
    assert torch.equal(target, paired_target)
    assert torch.equal(clean, example("test", 0)[0])
    assert not torch.equal(clean, shifted)
    assert not torch.equal(clean, example("train", 0)[0])
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "run"
        subprocess.run([sys.executable, str(Path(__file__).with_name("experiment.py")),
                        "--out", str(out), "--epochs", "1", "--train-size", "8",
                        "--eval-size", "4", "--batch-size", "4"], check=True)
        report = json.loads((out / "report.json").read_text())
        assert report["best_epoch"] == 1 and (out / "best.pt").is_file()
        assert len((out / "paired.csv").read_text().splitlines()) == 5
        for key in ("reference", "model"):
            result = report[key]
            assert abs(result["shifted"] - result["clean"] - result["shifted_minus_clean"]) < 1e-6
    print("Synthetic CLI smoke test passed.")


if __name__ == "__main__":
    main()
