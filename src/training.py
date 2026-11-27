from typing import List, Tuple, Optional, Set
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf

from src.config import ExperimentConfig
from src.data_loader import (
    DataBundle, make_dataset
)

from src.models import (
    build_resnet18,
    set_all_trainable,
    set_tail_trainable,
    custom_objects
)

@dataclass
class TrainingContext:
    active_method_name: Optional[str] = None
    active_method_dir: Optional[Path] = None
    active_fit_counter: int = 0

    logged_batch_caps: Set[Tuple[str, Optional[str], int, int, bool]] = field(default_factory=set)

# =============================================================================
# Original Model Management (Load or Train)
# =============================================================================
def load_or_train_original(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    bundle: DataBundle,
    seed: int,
    run_dir: Path,
    ) -> Tuple[tf.keras.Model, bool, str]:
    checkpoint = Path(cfg.checkpoint_paths[cfg.dataset])

    if checkpoint.exists():
        print(f"Loading pre-trained original model from: {checkpoint}")
        model = tf.keras.models.load_model(checkpoint, custom_objects=custom_objects(), compile=False, safe_mode=False)
        source = str(checkpoint)
    else:
        print(f"Checkpoint not found. Training a fresh ResNet-18 model for {cfg.original_epochs} epochs...")
        model = build_resnet18(bundle.input_shape, bundle.num_classes)
        sample_ds = make_dataset(bundle.train_items[:16], bundle.train_labels[:16], bundle, 16, False, False, False, seed)
        sample_x, _ = next(iter(sample_ds))

        output_is_logits = infer_output_is_logits(model, sample_x, True)
        model = train_supervised(
            model,
            bundle.train_items,
            bundle.train_labels,
            cfg,
            bundle,
            output_is_logits,
            cfg.original_epochs,
            cfg.batch_size,
            cfg.original_lr,
            ctx,
            seed,
            validation=None,
            train_all=True,
        )
        source = str(f"./checkpoints/{cfg.dataset}_trained_original.keras")
        model.save(source)
        print(f"Freshly trained original model saved to: {source}")

    sample_ds = make_dataset(bundle.train_items[:16], bundle.train_labels[:16], bundle, ctx, cfg, 16, False, False, False, seed)
    sample_x, _ = next(iter(sample_ds))
    output_is_logits = infer_output_is_logits(model, sample_x, cfg.output_is_logits)

    return model, output_is_logits, source

# =============================================================================
# Supervised Compilation & Training Routines
# =============================================================================
def compile_supervised(model: tf.keras.Model, output_is_logits: bool, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=output_is_logits),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

def train_supervised(
    model: tf.keras.Model,
    items: np.ndarray,
    labels: np.ndarray,
    cfg: ExperimentConfig,
    bundle: DataBundle,
    output_is_logits: bool,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    context: TrainingContext,
    seed: int,
    validation: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    train_all: bool = True,
    tail_layers: int = 0,
    ) -> tf.keras.Model:
    if train_all:
        set_all_trainable(model, True, freeze_batch_norm=False)
    else:
        set_tail_trainable(model, bundle.num_classes, tail_layers)

    compile_supervised(model, output_is_logits, learning_rate)
    train_ds = make_dataset(items, labels, bundle, context, cfg, batch_size, True, True, False, seed)
    validation_ds = None
    callbacks: List[tf.keras.callbacks.Callback] = []

    if validation is not None and len(validation[0]) > 0:
        validation_ds = make_dataset(validation[0], validation[1], bundle, context, cfg, batch_size, False, False, False, seed)
        callbacks.extend([
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(2, cfg.early_stopping_patience // 2),
                min_lr=1e-6,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=cfg.early_stopping_patience,
                restore_best_weights=True,
                verbose=1,
            ),
        ])

    if context.active_method_dir is not None:
        context.active_fit_counter += 1
        fit_name = f"fit_{context.active_fit_counter:02d}"
        backup_dir = context.active_method_dir / f"keras_backup_{fit_name}"
        backup_dir.mkdir(parents=True, exist_ok=True)
        callbacks.insert(0, tf.keras.callbacks.BackupAndRestore(
            backup_dir=str(backup_dir),
            save_freq="epoch",
            delete_checkpoint=False,
        ))
        callbacks.append(tf.keras.callbacks.CSVLogger(
            str(context.active_method_dir / f"{fit_name}_history.csv"),
            append=True,
        ))

    model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        verbose=2,
        callbacks=callbacks,
    )
    return model

# =============================================================================
# Model Output Inference Utilities
# =============================================================================
def infer_output_is_logits(model: tf.keras.Model, sample_batch: tf.Tensor, override: Optional[bool]) -> bool:
    if override is not None:
        return bool(override)
    last_layer = model.layers[-1]
    activation = getattr(last_layer, "activation", None)
    activation_name = getattr(activation, "__name__", "")
    if activation_name == "softmax":
        return False
    if activation_name == "linear":
        return True
    output = tf.cast(model(sample_batch[:8], training=False), tf.float32)
    nonnegative = bool(tf.reduce_all(output >= 0.0).numpy())
    sums_close = bool(tf.reduce_all(tf.abs(tf.reduce_sum(output, axis=-1) - 1.0) < 1e-3).numpy())
    return not (nonnegative and sums_close)
