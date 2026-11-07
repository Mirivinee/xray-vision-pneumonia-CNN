# Pediatric Chest X-ray Pneumonia Classification

An academic deep-learning project for classifying pediatric chest X-rays as **NORMAL** or **PNEUMONIA**. It compares a scratch-built CNN with class-imbalance strategies and ImageNet-pretrained transfer-learning models, then uses Grad-CAM to visualize model attention.

> **Important:** This repository is for educational and research use only. It is not a medical device and must not be used to diagnose, screen, or guide treatment.

## What this project does

- Prepares a reproducible, stratified train/validation split and checks the prepared images against a SHA-256 manifest.
- Compares three CNN training strategies: class weighting, minority-class oversampling, and training-time augmentation.
- Trains DenseNet121 and ResNet50 models with frozen and fine-tuned backbones.
- Selects classification thresholds using validation data, targeting at least 90% sensitivity to PNEUMONIA before test evaluation.
- Creates experiment metrics and Grad-CAM visualizations.

The experiments are implemented primarily as Jupyter notebooks. Shared dataset validation and evaluation utilities are in `src/`.

## Results

The table below reports **historical baseline results** saved with the repository. They were not rerun for the current dataset manifest, and should not be treated as a controlled comparison with future runs.

| Historical baseline | Test accuracy | Macro F1 | NORMAL recall | PNEUMONIA recall |
|---|---:|---:|---:|---:|
| Class-weighted CNN | 0.7735 | 0.7378 | 0.5411 | 0.9121 |
| Oversampling CNN | 0.6262 | 0.3851 | 0.0000 | 1.0000 |
| Training augmentation CNN | 0.7201 | 0.6251 | 0.2900 | 0.9767 |

The oversampling model predicted every test image as PNEUMONIA, so its zero NORMAL recall is an important failure despite its perfect PNEUMONIA recall. See [experiment results and provenance](docs/experiment_results.md) for details.

**No fresh, canonical-split seven-model comparison is currently recorded.** The transfer-learning notebook writes new results after all seven models have been trained and evaluated.

## Dataset

This project uses the [Chest X-Ray Images (Pneumonia) dataset on Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). The images are **not included** in this repository; download and use them in accordance with the dataset's terms.

The checked-in manifest describes the currently verified prepared split: 4,685 training, 521 validation, and 618 test images (5,824 total). Place the prepared dataset somewhere on your machine, then verify it from the repository root:

```powershell
python src/data/validate_dataset.py --split-dir "C:\path\to\chest_xray_cnn_splits"
```

The directory should contain `train/`, `val/`, and `test/` folders, each with `NORMAL/` and `PNEUMONIA/` subfolders. The validator checks file paths, hashes, duplicate image contents, and split counts against `data/dataset_manifest.csv` and `data/dataset_manifest_summary.json`.

For split provenance, preprocessing details, and limitations, see [the methodology](docs/methodology.md).

## Setup

The pinned environment targets **Python 3.12**. From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Select this environment as the Jupyter kernel in your editor. Run notebooks from the repository root so project-relative paths work as expected. TensorFlow training performance depends on your hardware; the documented native-Windows setup is CPU-only.

## Run the experiments

Run the notebooks in this order:

1. **Prepare data:** `notebooks/01_data_preparation/01_chest_xray_train_val_test_split.ipynb` creates the split; `02_data_eda_visualization.ipynb` explores it. Existing split folders are preserved rather than overwritten.
2. **Train baselines:** Run `01_baseline_cnn_class_weighted.ipynb`, `02_baseline_cnn_oversampling.ipynb`, and `03_baseline_cnn_augmentation.ipynb` in `notebooks/02_baseline_cnn/`.
3. **Train transfer-learning models and evaluate:** Run `notebooks/03_transfer_learning/03_transfer_learning_comparison.ipynb`. It trains frozen and fine-tuned DenseNet121 and ResNet50 configurations and, once all seven models are available, selects operating points on validation data before evaluating on the held-out test set.
4. **Inspect explanations:** Run `notebooks/04_explainability/04_gradcam_analysis.ipynb` after the current-run transfer-learning checkpoints exist.

To run a notebook while keeping its original file and outputs unchanged, use the `nbclient` runner. For example:

```powershell
python -m src.run_notebook --input notebooks/02_baseline_cnn/01_baseline_cnn_class_weighted.ipynb --output results/baseline_cnn/seed42_run01/notebooks/01_baseline_cnn_class_weighted.ipynb
```

After training all seven models, the evaluation can also be run from the repository root with:

```powershell
python src/evaluation/evaluate_experiments.py --run-id seed42_run01
```

Run the focused unit tests with:

```powershell
python -m pytest tests -q
```

## Repository layout

```text
notebooks/
  01_data_preparation/   Dataset split and exploratory analysis
  02_baseline_cnn/       Imbalance helpers and baseline experiments
  03_transfer_learning/  DenseNet121 and ResNet50 comparison
  04_explainability/     Grad-CAM analysis
src/
  data/                  Dataset manifest validation
  evaluation/            Metrics, threshold selection, and comparison
docs/                    Methodology, results provenance, and presentation guide
data/                    Dataset manifest and summary (not image data)
models/                  Existing model checkpoints and output locations
results/                 Historical outputs and experiment output locations
tests/                   Unit tests
```

## Evaluation and limitations

- Thresholds are chosen on validation data to maximize precision while meeting the 90% PNEUMONIA sensitivity target; the selected threshold is fixed before test evaluation.
- Historical baseline scores come from an earlier train/validation allocation. Do not compare them directly with new runs as if they used identical data.
- The split is not patient-grouped, so patient-level leakage cannot be ruled out. Exact hashes detect byte-identical images, not near-duplicates or images from the same patient.
- The dataset may contain label noise, acquisition artifacts, and demographic or source-specific bias. Results do not establish clinical validity or external generalization.
- Grad-CAM is a qualitative visualization; it does not prove that a model used clinically meaningful evidence.

Read [the methodology](docs/methodology.md) and [results provenance](docs/experiment_results.md) before interpreting scores. Existing checkpoints are not all backed by verified training histories; new run-specific model files and datasets should not be committed without an explicit artifact-storage decision.
