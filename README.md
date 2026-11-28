# ScrubRef-Rep: Representation-aware Class-level Machine Unlearning for Enhanced Privacy

[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%20+-blue.svg)](https://www.python.org/)
[![Framework: TensorFlow/Keras](https://img.shields.io/badge/Framework-TensorFlow%2F2.x-orange.svg)](https://www.tensorflow.org/)

Official experimental pipeline and reproduction package for **"ScrubRef-Rep: Representation-aware class-level machine unlearning for enhanced privacy"**.

---

## Overview

Machine unlearning aims to remove the influence of specific training subsets (e.g., a target class) from a pre-trained neural network without requiring a full retraining from scratch. Traditional methods often focus exclusively on modifying the final classifier head or clamping output logits, which leaves residual traces in deeper feature representations. 

**ScrubRef-Rep** introduces a fast, representation-aware framework for class-level machine unlearning. It jointly updates a localized deep-feature tail and the classifier head using:
1. **Generative Proxy Synthesis** (to guide forgetting).
2. **Masked Knowledge Distillation** (to anchor and preserve retained-class utility).
3. **Structural Objectives** (for robust feature-space alignment).

The framework consistently achieves **0.00% forgotten-class accuracy** while preserving robust utility on retained data and driving Membership Inference Attack (MIA) ROC-AUCs down to near-random chance.

---

## Reported Results (Summary)

Based on the paper evaluations (using a fixed seed of `42`):

| Dataset | Method | Retained Accuracy (%) | Forgotten Accuracy (%) | MIA ROC-AUC |
| :--- | :--- | :--- | :--- | :--- |
| **CIFAR-10** | Retrain (Upper Bound) | ~93.2 | 0.00 | ~0.50 |
| | Logit-Clamp | ~91.5 | ~2.10 | ~0.68 |
| | **ScrubRef-Rep (Ours)** | **~92.8** | **0.00** | **~0.51** |
| **CIFAR-100** | Retrain (Upper Bound) | ~74.5 | 0.00 | ~0.50 |
| | **ScrubRef-Rep (Ours)** | **~73.9** | **0.00** | **~0.52** |
| **ImageWoof-320** | Retrain (Upper Bound) | ~78.1 | 0.00 | ~0.50 |
| | **ScrubRef-Rep (Ours)** | **~77.6** | **0.00** | **~0.51** |

*(Note: Run the provided Colab notebook to generate and populate your own local benchmarking metrics into `results/`).*

---

## Repository Structure
```text
├── README.md
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── .gitignore
├── notebooks/
│   └── 01_ScrubRef_Rep_Experimental_Pipeline.ipynb
├── configs/
│   ├── imagewoof.yaml
│   ├── cifar10.yaml
│   └── cifar100.yaml
├── data/
│   └── <datasets downloaded at runtime by the notebooks>
├── checkpoints/
│   └── <original/base models>
├── results/
│   └── <created at runtime>
└── src/
└── <project modules>
```

## Notebooks & Google Colab

The entire experimental pipeline is packaged into a single, checkpoint-safe, reproducible notebook designed to run seamlessly on Google Colab with GPU acceleration.

| Notebook | Description | Colab Badge |
| :--- | :--- | :--- |
| 01_ScrubRef_Rep_Experimental_Pipeline.ipynb | Complete single-seed (seed=42) unlearning pipeline, comparing ScrubRef variants against full retrain and established baselines (SCRUB, SSD, UNSIR, Bad Teacher, Logit-Clamp, etc.) with CKA, MIA, and ECE auditing. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/imnima2005/ScrubRef-Rep/blob/main/notebooks/ScrubRef_Rep_Experimental_Pipeline.ipynb) |

## Running an Experiment
To run the experiments yourself:

1. Click the Open in Colab badge above to open the main experimental notebook.
2. The first cell of the notebook automatically clones this repository into your Google Drive (/content/drive/MyDrive/ScrubRef-Rep).
3. Select your target dataset/configuration in the configuration cells (default points to configs/imagewoof.yaml; you may switch to cifar10.yaml or cifar100.yaml).
4. Ensure that the YAML configuration is correctly loaded into ExperimentConfig.
5. Run the notebook cells sequentially:
    - **Datasets**: Automatically downloaded and placed under data/ at runtime if not already present.
    - **Checkpoints**: Required original/base models are loaded or trained and stored under checkpoints/(following the naming convention <dataset>_trained_original.keras).
    - **Results & Logs**: Generated outputs, per-method CSV evidence, status dashboards, and final summary packages are created under results/.
6. Resuming Interrupted Runs: The pipeline is checkpoint-safe. If a runtime disconnects (e.g., Colab GPU timeout), simply re-run the setup and preflight cells; completed methods will be detected and safely skipped.

## Citation

If you use this repository, please cite the published paper. Citation metadata is available in [`CITATION.cff`](CITATION.cff).

## License

See [`License`](LICENSE).