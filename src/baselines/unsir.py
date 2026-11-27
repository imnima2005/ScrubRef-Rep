import numpy as np
import tensorflow as tf

import gc

from typing import Sequence

from src.config import ExperimentConfig
from src.data_loader import (
    DataBundle,
    UnlearningSplit,
    materialize_items
)
from src.models import (
    clone_with_weights
)
from src.training import (
    train_supervised,
    TrainingContext
)

from src.proxy_generation import generate_unsir_error_maximizing_noise

# =============================================================================
# UNSIR Baseline
# =============================================================================
def unsir_baseline(
    original: tf.keras.Model,
    split: UnlearningSplit,
    bundle: DataBundle,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
) -> tf.keras.Model:
    """GPU-safe UNSIR-style impair-and-repair baseline."""
    noise_count = min(int(cfg.proxy_count), 64)
    noise, noise_labels = generate_unsir_error_maximizing_noise(
        original,
        bundle,
        forget_classes,
        output_is_logits,
        count=noise_count,
        steps=int(cfg.unsir_noise_steps),
        seed=seed,
    )
    model = clone_with_weights(original)
    retain_images, retain_labels = materialize_items(
        split.retain_train_items,
        split.retain_train_labels,
        bundle,
        cfg,
        ctx,
        limit=min(len(noise), len(split.retain_train_items)),
        seed=seed,
    )
    impair_images = np.concatenate([retain_images, noise], axis=0)
    impair_labels = np.concatenate([retain_labels, noise_labels], axis=0)
    array_bundle = DataBundle(
        name=bundle.name,
        train_items=impair_images,
        train_labels=impair_labels,
        test_items=impair_images,
        test_labels=impair_labels,
        class_names=bundle.class_names,
        image_size=bundle.image_size,
        path_mode=False,
    )
    model = train_supervised(
        model,
        impair_images,
        impair_labels,
        cfg,
        array_bundle,
        output_is_logits,
        epochs=1,
        batch_size=cfg.batch_size,
        learning_rate=cfg.unsir_impair_lr,
        context=ctx,
        seed=seed,
        train_all=True,
    )
    model = train_supervised(
        model,
        retain_images,
        retain_labels,
        cfg,
        array_bundle,
        output_is_logits,
        epochs=max(1, cfg.baseline_epochs // 2),
        batch_size=cfg.batch_size,
        learning_rate=cfg.unsir_repair_lr,
        context=ctx,
        seed=seed + 1,
        train_all=True,
    )
    del noise, noise_labels, retain_images, retain_labels, impair_images, impair_labels
    gc.collect()
    return model