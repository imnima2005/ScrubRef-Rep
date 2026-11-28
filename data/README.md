# Data Directory

This directory is designated for storing and caching dataset files used in the **ScrubRef-Rep** experimental pipeline (CIFAR-10, CIFAR-100, and ImageWoof-320).

## Directory Structure
```text
data/
├── cifar-10-batches-py/      # Automatically populated if using CIFAR-10
├── cifar-100-python/         # Automatically populated if using CIFAR-100
└── imagewoof2/               # Automatically populated if using ImageWoof-320
```

## Dataset Handling & Automated Downloads
- Runtime Automated Download: The pipeline relies on src.data_loader configured via YAML files in the configs/ directory. Depending on the active configuration (imagewoof.yaml, cifar10.yaml, or cifar100.yaml), the loader fetches, unpacks, and prepares the dataset under this data/ directory at runtime.

- Manual Placement (Optional): If you prefer not to download datasets dynamically during Colab or local execution (e.g., due to API limits or offline environments), you can manually download and extract the corresponding dataset into this folder following the standard directory structure above.

## Supported Datasets
1. ImageWoof-320 (Default active dataset in imagewoof.yaml): A subset of 10 classes from ImageNet designed for fast training and benchmarking.
2. CIFAR-10: Standard 10-class image classification dataset.
3. CIFAR-100: Fine-grained 100-class image classification dataset.

> **Note**: Large original model checkpoints are stored separately under the checkpoints/ directory, while experiment outputs and logs are written to results/.