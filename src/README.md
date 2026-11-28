# Source Code Overview (`src/`)

This directory contains the core implementation of the **ScrubRef-Rep** framework along with benchmark datasets, baselines, evaluation metrics, and experimental orchestration pipelines.

---

## Module Organization
```text
src/
├── baselines/                  # Baseline unlearning implementations
│   ├── distillation.py         # Knowledge distillation baselines
│   ├── simple.py               # Retrain, fine-tune, bad-teacher, etc.
│   ├── ssd.py                  # Selective Synaptic Dampening (SSD)
│   └── unsir.py                # UNSIR (error-minimizing noise) baseline
├── config.py                   # Experiment schema & YAML configuration parser
├── context.py                  # Runtime training states and tracking context
├── data_loader.py              # Data partitioning (Retain / Forget / Test) & loaders
├── experiment_runner.py        # Top-level experiment orchestration and loops
├── metrics.py                  # Evaluation suite (Accuracy, MIA, Privacy risk, etc.)
├── models.py                   # Backbone architectures & wrapper classes
├── proxy_generation.py         # Generative synthetic proxy synthesis for unlearning
├── reporting.py                # Summary tables, LaTeX export, and result logging
├── representation_audit.py     # Feature-space auditing (CKA, SVCCA, t-SNE, latent shifts)
├── scrubref.py                 # Core ScrubRef-Rep 2-phase unlearning engine
├── training.py                 # Model training, fine-tuning, and loss loops
└── utils.py                    # Seeding, device management, and file I/O helpers
```

## Component Descriptions
1. **Core Framework**
    - **scrubref.py**: Implements the proposed two-phase method:
        1. Scrubbing Phase: Combines generative proxy synthesis, masked knowledge distillation, and feature-space structural objectives.
        2. Refinement Phase: Retained-only utility recovery.
    - **proxy_generation.py**: Handles proxy generation targeting the forgotten distribution without accessing raw forget-class data.
    - **representation_audit.py**: Audits deep latent representations before and after unlearning to verify representational erasure.

2. **Baselines (baselines/)**
    - **simple.py**: Standard reference baselines (Retrain from scratch, Fine-tuning, NegGrad, Random Labeling).
    - **distillation.py**: Distillation-based unlearning baselines.
    - **ssd.py**: Selective Synaptic Dampening for parameter importance dampening.
    - **unsir.py**: Noise-based unlearning via error-minimizing proxies.

3. **Pipeline & Orchestration**
    - **config.py**: Strongly typed dataclasses representing experiment configurations loaded from configs/*.yaml.
    - **context.py**: Tracks runtime state (active method name, current output paths, batch caps) without global side effects.
    - **experiment_runner.py**: Executes benchmarking suites across multiple seeds and methods.

4. **Data, Models & Training**
    - **data_loader.py**: Splits datasets into retain/forget splits and prepares deterministic PyTorch DataLoader instances.
    - **models.py**: Instantiates supported backbones (ResNet, ViT, etc.) and model surgery utilities.
    - **training.py**: Core optimization loops, learning rate schedulers, and standard empirical training routines.

5. **Evaluation & Utilities**
    - **metrics.py**: Computes utility metrics (Retain/Forget accuracy, Test accuracy) and membership inference attack (MIA ROC-AUC) scores.
    - **reporting.py**: Formats evaluation metrics into structured CSVs, markdown tables, and LaTeX reports.
    - **utils.py**: Reproducibility helpers (seed pinning, hardware configuration, checkpoint loading).