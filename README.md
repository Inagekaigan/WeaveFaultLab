# WeaveFaultLab

Locate missing thread segments in synthetic woven textures. This self-contained PyTorch experiment generates labeled 48 × 48 inputs on demand. No downloads or private data are required for the dataset.

## Research question

How does the CNN's one minus mask IoU change under the following intervention? Reduce illumination and add a horizontal brightness gradient. Compare its absolute error levels and its paired degradation against an empty mask (every target has positive area). A small change can coexist with poor performance in both conditions.

## Windows quick start

From the repository directory, use Python 3.12 and a CUDA-compatible NVIDIA driver for GPU training.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu128
& $python smoke_test.py
& $python experiment.py --out runs/seed42 --device cuda --seed 42
```

For CPU training, use the CPU wheel index `https://download.pytorch.org/whl/cpu` and pass `--device cpu`. The default batch size is 16. Use a new output directory for each run.

## Evaluation design

Training, validation and test scenes have separate random seed streams. Each test index generates two observations from the same underlying scene with the same target. The CNN trains on clean-condition examples. The lowest clean validation error selects the checkpoint, then both test conditions use that checkpoint.

`report.json` records settings, library versions, validation history and the mean scene error for each condition. Positive shifted-minus-clean values indicate degradation. A percentile 95% interval resamples whole paired test scenes with replacement 1,000 times. It describes variation across generated scenes conditional on one trained model. `paired.csv` contains the scene-level errors, and `best.pt` contains the selected weights.

Hold `--data-seed` fixed when comparing training seeds or architectures. Repeat with seeds 42, 43 and 44 and report individual results. Vary the data seed separately to investigate sensitivity to finite samples. For real deployment claims, evaluate on independently sourced, appropriately licensed observations.

## Scope

Idealized periodic textures omit the fiber variation, camera geometry and defects of physical textiles. The repository supplies a synthetic benchmark and a runnable pipeline. Accuracy and robustness should be reported from recorded runs.
