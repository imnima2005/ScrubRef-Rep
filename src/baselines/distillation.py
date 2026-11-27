import numpy as np
import tensorflow as tf
import math
import time
import gc

from typing import List, Tuple

from src.data_loader import (
    DataBundle,
    UnlearningSplit,
    make_dataset
)

from src.models import (
    clone_with_weights,
    fresh_clone,
    set_all_trainable,
    output_to_probs,
    set_tail_trainable,
)

from src.training import TrainingContext
from src.config import ExperimentConfig
from src.scrubref import categorical_kl


# =============================================================================
# Knowledge Distillation Baselines
# =============================================================================
def bad_teacher_baseline(
    original: tf.keras.Model,
    split: UnlearningSplit,
    bundle: DataBundle,
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
) -> tf.keras.Model:
    """Memory-safe Bad Teacher-style baseline using a uniform incompetent teacher."""
    student = clone_with_weights(original)
    competent = original
    competent.trainable = False
    set_tail_trainable(
        student,
        bundle.num_classes,
        max(4, min(int(cfg.representation_tail_layers), 8)),
    )
    optimizer = tf.keras.optimizers.Adam(min(float(cfg.baseline_lr), 2e-4))
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    manager = None

    if ctx.active_method_dir is not None:
        checkpoint = tf.train.Checkpoint(student=student, optimizer=optimizer, epoch=epoch_var)
        manager = tf.train.CheckpointManager(
            checkpoint,
            str(ctx.active_method_dir / "custom_checkpoint"),
            max_to_keep=2,
        )
        if manager.latest_checkpoint:
            checkpoint.restore(manager.latest_checkpoint).expect_partial()
            print("Resumed Bad Teacher at epoch", int(epoch_var.numpy()))

    retain_ds = make_dataset(
        split.retain_train_items,
        split.retain_train_labels,
        bundle,
        ctx,
        cfg,
        cfg.batch_size,
        True,
        True,
        True,
        seed,
    )
    forget_ds = make_dataset(
        split.forget_train_items,
        split.forget_train_labels,
        bundle,
        ctx,
        cfg,
        cfg.batch_size,
        True,
        True,
        True,
        seed + 1,
    )
    retain_it, forget_it = iter(retain_ds), iter(forget_ds)
    steps = max(1, math.ceil(len(split.retain_train_items) / cfg.batch_size))

    @tf.function(reduce_retracing=True)
    def step(
        retain_images: tf.Tensor,
        retain_labels: tf.Tensor,
        forget_images: tf.Tensor,
    ) -> tf.Tensor:
        with tf.GradientTape() as tape:
            student_retain = student(retain_images, training=True)
            student_forget = student(forget_images, training=True)
            competent_retain = competent(retain_images, training=False)
            retain_probs = output_to_probs(
                competent_retain,
                output_is_logits,
                cfg.kd_temperature,
            )
            student_retain_probs = output_to_probs(
                student_retain,
                output_is_logits,
                cfg.kd_temperature,
            )
            student_forget_probs = output_to_probs(
                student_forget,
                output_is_logits,
                cfg.kd_temperature,
            )
            incompetent_probs = tf.fill(
                tf.shape(student_forget_probs),
                tf.cast(1.0 / bundle.num_classes, student_forget_probs.dtype),
            )
            ce = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    retain_labels,
                    student_retain,
                    from_logits=output_is_logits,
                )
            )
            kd_retain = categorical_kl(retain_probs, student_retain_probs)
            kd_forget = categorical_kl(incompetent_probs, student_forget_probs)
            loss = ce + 0.5 * kd_retain + 0.5 * kd_forget
        gradients = tape.gradient(loss, student.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        optimizer.apply_gradients(zip(gradients, student.trainable_variables))
        return loss

    for epoch in range(int(epoch_var.numpy()), cfg.baseline_epochs):
        started = time.perf_counter()
        losses: List[float] = []
        for _ in range(steps):
            retain_images, retain_labels = next(retain_it)
            forget_images, _ = next(forget_it)
            losses.append(float(step(retain_images, retain_labels, forget_images).numpy()))
        epoch_var.assign(epoch + 1)
        if manager is not None:
            manager.save(checkpoint_number=epoch + 1)
        print(
            f"Bad Teacher epoch {epoch + 1}/{cfg.baseline_epochs}: "
            f"loss={np.mean(losses):.6f}, elapsed={time.perf_counter() - started:.1f}s"
        )

    del competent, retain_ds, forget_ds, retain_it, forget_it, step
    gc.collect()
    return student

def scrub_baseline(
    original: tf.keras.Model,
    split: UnlearningSplit,
    bundle: DataBundle,
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
) -> tf.keras.Model:
    """Stable, bounded SCRUB-style baseline that avoids catastrophic collapse."""
    student = clone_with_weights(original)
    teacher = original
    teacher.trainable = False
    set_tail_trainable(
        student,
        bundle.num_classes,
        max(4, min(int(cfg.representation_tail_layers), 8)),
    )
    optimizer = tf.keras.optimizers.Adam(min(float(cfg.baseline_lr), 1e-4))
    epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    manager = None

    if ctx.active_method_dir is not None:
        checkpoint = tf.train.Checkpoint(student=student, optimizer=optimizer, epoch=epoch_var)
        manager = tf.train.CheckpointManager(
            checkpoint,
            str(ctx.active_method_dir / "custom_checkpoint_v6"),
            max_to_keep=2,
        )
        if manager.latest_checkpoint:
            checkpoint.restore(manager.latest_checkpoint).expect_partial()
            print("Resumed stable SCRUB at epoch", int(epoch_var.numpy()))

    retain_ds = make_dataset(
        split.retain_train_items,
        split.retain_train_labels,
        bundle,
        ctx,
        cfg,
        cfg.batch_size,
        True,
        True,
        True,
        seed,
    )
    forget_ds = make_dataset(
        split.forget_train_items,
        split.forget_train_labels,
        bundle,
        ctx,
        cfg,
        cfg.batch_size,
        True,
        True,
        True,
        seed + 1,
    )
    retain_it, forget_it = iter(retain_ds), iter(forget_ds)
    steps = max(1, math.ceil(len(split.retain_train_items) / cfg.batch_size))

    @tf.function(reduce_retracing=True)
    def combined_step(
        retain_images: tf.Tensor,
        retain_labels: tf.Tensor,
        forget_images: tf.Tensor,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            student_retain = student(retain_images, training=True)
            student_forget = student(forget_images, training=True)
            teacher_retain = teacher(retain_images, training=False)
            teacher_forget = teacher(forget_images, training=False)

            ce = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    retain_labels,
                    student_retain,
                    from_logits=output_is_logits,
                )
            )
            retain_kd = categorical_kl(
                output_to_probs(teacher_retain, output_is_logits, cfg.kd_temperature),
                output_to_probs(student_retain, output_is_logits, cfg.kd_temperature),
            )
            forget_divergence = categorical_kl(
                output_to_probs(teacher_forget, output_is_logits, cfg.kd_temperature),
                output_to_probs(student_forget, output_is_logits, cfg.kd_temperature),
            )
            bounded_forget = tf.math.tanh(forget_divergence)
            loss = ce + 0.5 * retain_kd - 0.05 * bounded_forget

        gradients = tape.gradient(loss, student.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 1.0)
        optimizer.apply_gradients(zip(gradients, student.trainable_variables))
        return loss, retain_kd, forget_divergence

    for epoch in range(int(epoch_var.numpy()), cfg.baseline_epochs):
        started = time.perf_counter()
        losses: List[float] = []
        retain_kds: List[float] = []
        forget_divergences: List[float] = []
        for _ in range(steps):
            retain_images, retain_labels = next(retain_it)
            forget_images, _ = next(forget_it)
            loss, retain_kd, forget_divergence = combined_step(
                retain_images,
                retain_labels,
                forget_images,
            )
            losses.append(float(loss.numpy()))
            retain_kds.append(float(retain_kd.numpy()))
            forget_divergences.append(float(forget_divergence.numpy()))

        epoch_var.assign(epoch + 1)
        if manager is not None:
            manager.save(checkpoint_number=epoch + 1)
        print(
            f"Stable SCRUB epoch {epoch + 1}/{cfg.baseline_epochs}: "
            f"loss={np.mean(losses):.6f}, "
            f"retain_kd={np.mean(retain_kds):.6f}, "
            f"forget_divergence={np.mean(forget_divergences):.6f}, "
            f"elapsed={time.perf_counter() - started:.1f}s"
        )

    del teacher, retain_ds, forget_ds, retain_it, forget_it, combined_step
    gc.collect()
    return student