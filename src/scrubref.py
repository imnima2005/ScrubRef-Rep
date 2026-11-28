from typing import Dict, Tuple, Sequence, Optional, List

import time
import math

import numpy as np
import tensorflow as tf

from src.data_loader import (
    DataBundle,
    UnlearningSplit,
    make_dataset
)

from src.training import TrainingContext
from src.config import ExperimentConfig
from src.utils import (
    set_global_determinism
)

from src.models import (
    clone_with_weights,
    set_tail_trainable,
    build_feature_model,
    output_to_probs,
    classifier_layer
)

# =============================================================================
# Loss & Divergence Utilities
# =============================================================================
def categorical_kl(target: tf.Tensor, prediction: tf.Tensor) -> tf.Tensor:
    target = tf.clip_by_value(target, 1e-7, 1.0)
    prediction = tf.clip_by_value(prediction, 1e-7, 1.0)
    return tf.reduce_mean(tf.reduce_sum(target * (tf.math.log(target) - tf.math.log(prediction)), axis=-1))

# =============================================================================
# ScrubRef Core Unlearning Engine
# =============================================================================
def scrubref_train(
    original_model: tf.keras.Model,
    split: UnlearningSplit,
    bundle: DataBundle,
    proxies: np.ndarray,
    proxy_labels: np.ndarray,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    representation_aware: bool,
) -> Tuple[tf.keras.Model, Dict[str, float]]:
    set_global_determinism(seed)
    student = clone_with_weights(original_model)
    teacher = clone_with_weights(original_model)
    teacher.trainable = False
    tail_layers = cfg.representation_tail_layers if representation_aware else cfg.head_tail_layers
    trainable_names = set_tail_trainable(student, bundle.num_classes, tail_layers)

    optimizer = tf.keras.optimizers.Adam(cfg.scrub_lr)
    optimizer_refine = tf.keras.optimizers.Adam(cfg.refine_lr)
    scrub_epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    refine_epoch_var = tf.Variable(0, dtype=tf.int64, trainable=False)

    checkpoint_manager = None
    if ctx.active_method_dir is not None:
        checkpoint = tf.train.Checkpoint(
            student=student,
            scrub_optimizer=optimizer,
            refine_optimizer=optimizer_refine,
            scrub_epoch=scrub_epoch_var,
            refine_epoch=refine_epoch_var,
        )
        checkpoint_manager = tf.train.CheckpointManager(
            checkpoint,
            str(ctx.active_method_dir / "custom_checkpoint"),
            max_to_keep=2,
        )
        if checkpoint_manager.latest_checkpoint:
            checkpoint.restore(checkpoint_manager.latest_checkpoint).expect_partial()
            print(
                "Resumed ScrubRef checkpoint:",
                checkpoint_manager.latest_checkpoint,
                "scrub_epoch=", int(scrub_epoch_var.numpy()),
                "refine_epoch=", int(refine_epoch_var.numpy()),
            )

    student_features = build_feature_model(student, bundle.num_classes)
    teacher_features = build_feature_model(teacher, bundle.num_classes)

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
    proxy_bundle = DataBundle(
        name="proxy",
        train_items=proxies,
        train_labels=proxy_labels,
        test_items=proxies,
        test_labels=proxy_labels,
        class_names=bundle.class_names,
        image_size=bundle.image_size,
        path_mode=False,
    )
    proxy_ds = make_dataset(proxies, proxy_labels, proxy_bundle, ctx, cfg, cfg.batch_size, True, False, True, seed + 1)
    retain_iterator = iter(retain_ds)
    proxy_iterator = iter(proxy_ds)
    steps_per_epoch = max(1, math.ceil(len(split.retain_train_items) / cfg.batch_size))

    @tf.function(reduce_retracing=True)
    def train_step(retain_images: tf.Tensor, retain_labels: tf.Tensor, proxy_images: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        mixed_images, mixed_labels = mixup_batch(retain_images, retain_labels, bundle.num_classes, cfg.mixup_alpha)
        with tf.GradientTape() as tape:
            student_retain_output = student(mixed_images, training=True)
            student_proxy_output = student(proxy_images, training=True)
            teacher_retain_output = teacher(mixed_images, training=False)

            retain_ce = categorical_ce_from_output(mixed_labels, student_retain_output, output_is_logits)
            teacher_masked = masked_distribution(
                teacher_retain_output, output_is_logits, forget_classes, cfg.kd_temperature
            )
            student_masked = masked_distribution(
                student_retain_output, output_is_logits, forget_classes, cfg.kd_temperature
            )
            retain_kd = categorical_kl(teacher_masked, student_masked) * (cfg.kd_temperature ** 2)

            student_proxy_probs = output_to_probs(student_proxy_output, output_is_logits)
            mass = forgot_mass(student_proxy_probs, forget_classes)
            forget_output_loss = tf.reduce_mean(-tf.math.log(tf.clip_by_value(1.0 - mass, 1e-7, 1.0)))
            entropy = retained_entropy(student_proxy_probs, forget_classes)
            forget_entropy_loss = -tf.reduce_mean(entropy)

            student_retain_features = tf.reshape(
                tf.cast(student_features(mixed_images, training=True), tf.float32),
                [tf.shape(mixed_images)[0], -1],
            )
            teacher_retain_features = tf.reshape(
                tf.cast(teacher_features(mixed_images, training=False), tf.float32),
                [tf.shape(mixed_images)[0], -1],
            )
            student_retain_features = tf.math.l2_normalize(student_retain_features, axis=1)
            teacher_retain_features = tf.math.l2_normalize(teacher_retain_features, axis=1)
            retain_feature_loss = tf.reduce_mean(tf.square(student_retain_features - teacher_retain_features))

            forget_feature_loss = tf.constant(0.0, tf.float32)
            if representation_aware:
                student_proxy_features = tf.reshape(
                    tf.cast(student_features(proxy_images, training=True), tf.float32),
                    [tf.shape(proxy_images)[0], -1],
                )
                student_proxy_features = tf.math.l2_normalize(student_proxy_features, axis=1)
                retained_centroid = tf.math.l2_normalize(
                    tf.reduce_mean(teacher_retain_features, axis=0, keepdims=True), axis=1
                )
                cosine = tf.reduce_sum(student_proxy_features * retained_centroid, axis=1)
                forget_feature_loss = tf.reduce_mean(1.0 - cosine)

            total_loss = (
                cfg.retain_ce_weight * retain_ce
                + cfg.retain_kd_weight * retain_kd
                + cfg.retain_feature_weight * retain_feature_loss
                + cfg.forget_output_weight * forget_output_loss
                + cfg.forget_entropy_weight * forget_entropy_loss
                + cfg.forget_feature_weight * forget_feature_loss
            )

        gradients = tape.gradient(total_loss, student.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, cfg.gradient_clip_norm)
        optimizer.apply_gradients(zip(gradients, student.trainable_variables))
        return (
            total_loss,
            retain_ce,
            retain_kd,
            retain_feature_loss,
            forget_output_loss,
            forget_entropy_loss,
            forget_feature_loss,
            gradient_global_norm(gradients),
        )

    probe_images, _ = next(proxy_iterator)
    with tf.GradientTape() as audit_tape:
        audit_output = student(probe_images, training=True)
        audit_probs = output_to_probs(audit_output, output_is_logits)
        audit_mass = forgot_mass(audit_probs, forget_classes)
        audit_loss = tf.reduce_mean(-tf.math.log(tf.clip_by_value(1.0 - audit_mass, 1e-7, 1.0)))
    audit_gradients = audit_tape.gradient(audit_loss, student.trainable_variables)
    proxy_gradient_norm = float(gradient_global_norm(audit_gradients).numpy())
    if not np.isfinite(proxy_gradient_norm) or proxy_gradient_norm <= 0.0:
        raise RuntimeError("The proxy forget branch has zero or invalid gradient.")

    last_scrub_loss = float("nan")
    for epoch in range(int(scrub_epoch_var.numpy()), cfg.scrub_epochs):
        epoch_values: List[np.ndarray] = []
        epoch_started = time.perf_counter()
        for _ in range(steps_per_epoch):
            retain_images, retain_labels = next(retain_iterator)
            proxy_images, _ = next(proxy_iterator)
            values = train_step(retain_images, retain_labels, proxy_images)
            epoch_values.append(np.asarray([float(v.numpy()) for v in values], dtype=np.float64))
        means = np.mean(epoch_values, axis=0)
        last_scrub_loss = float(means[0])
        scrub_epoch_var.assign(epoch + 1)
        if checkpoint_manager is not None:
            checkpoint_manager.save(checkpoint_number=epoch + 1)
        print({
            "phase": "scrub",
            "variant": "representation" if representation_aware else "head",
            "epoch": epoch + 1,
            "epochs": cfg.scrub_epochs,
            "loss": last_scrub_loss,
            "forget_output": float(means[4]),
            "forget_feature": float(means[6]),
            "elapsed_seconds": time.perf_counter() - epoch_started,
        })

    if cfg.enable_main_method_logit_surgery:
        apply_logit_surgery(student, bundle.num_classes, forget_classes, cfg.logit_surgery_shift)

    set_tail_trainable(student, bundle.num_classes, tail_layers)
    retain_refine_ds = make_dataset(
        split.retain_train_items,
        split.retain_train_labels,
        bundle,
        ctx,
        cfg,
        cfg.batch_size,
        True,
        True,
        True,
        seed + 2,
    )
    refine_iterator = iter(retain_refine_ds)
    refine_steps = max(1, math.ceil(len(split.retain_train_items) / cfg.batch_size))

    @tf.function(reduce_retracing=True)
    def refine_step(images: tf.Tensor, labels: tf.Tensor) -> tf.Tensor:
        mixed_images, mixed_labels = mixup_batch(images, labels, bundle.num_classes, cfg.mixup_alpha)
        with tf.GradientTape() as tape:
            student_output = student(mixed_images, training=True)
            teacher_output = teacher(mixed_images, training=False)
            ce = categorical_ce_from_output(mixed_labels, student_output, output_is_logits)
            teacher_masked = masked_distribution(teacher_output, output_is_logits, forget_classes, cfg.kd_temperature)
            student_masked = masked_distribution(student_output, output_is_logits, forget_classes, cfg.kd_temperature)
            kd = categorical_kl(teacher_masked, student_masked) * (cfg.kd_temperature ** 2)
            loss = ce + cfg.retain_kd_weight * kd
        gradients = tape.gradient(loss, student.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, cfg.gradient_clip_norm)
        optimizer_refine.apply_gradients(zip(gradients, student.trainable_variables))
        return loss

    for epoch in range(int(refine_epoch_var.numpy()), cfg.refine_epochs):
        epoch_started = time.perf_counter()
        losses = []
        for _ in range(refine_steps):
            images, labels = next(refine_iterator)
            losses.append(float(refine_step(images, labels).numpy()))
        refine_epoch_var.assign(epoch + 1)
        if checkpoint_manager is not None:
            checkpoint_manager.save(checkpoint_number=cfg.scrub_epochs + epoch + 1)
        print({
            "phase": "refine",
            "epoch": epoch + 1,
            "epochs": cfg.refine_epochs,
            "loss": float(np.mean(losses)),
            "elapsed_seconds": time.perf_counter() - epoch_started,
        })

    if cfg.enable_main_method_clamp:
        student = confidence_clamp(
            student,
            proxies,
            proxy_labels,
            bundle,
            forget_classes,
            output_is_logits,
            cfg,
            ctx,
            seed,
        )

    metadata = {
        "proxy_gradient_norm": proxy_gradient_norm,
        "trainable_layer_count": float(len(trainable_names)),
        "representation_aware": float(representation_aware),
        "final_scrub_loss": last_scrub_loss,
        "resumed_scrub_epoch": float(scrub_epoch_var.numpy()),
        "resumed_refine_epoch": float(refine_epoch_var.numpy()),
    }
    return student, metadata

# =============================================================================
# Prediction and Distribution Utilities
# =============================================================================
def confidence_clamp(
    model: tf.keras.Model,
    proxies: np.ndarray,
    proxy_labels: np.ndarray,
    bundle: DataBundle,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
) -> tf.keras.Model:
    set_tail_trainable(model, bundle.num_classes, cfg.head_tail_layers)
    optimizer = tf.keras.optimizers.Adam(cfg.refine_lr * 0.1)
    proxy_bundle = DataBundle(
        name="proxy",
        train_items=proxies,
        train_labels=proxy_labels,
        test_items=proxies,
        test_labels=proxy_labels,
        class_names=bundle.class_names,
        image_size=bundle.image_size,
        path_mode=False,
    )
    ds = make_dataset(proxies, proxy_labels, proxy_bundle, ctx, cfg, cfg.batch_size, True, False, False, seed)
    for _ in range(cfg.clamp_epochs):
        for images, _ in ds:
            with tf.GradientTape() as tape:
                probs = output_to_probs(model(images, training=True), output_is_logits)
                mass = forgot_mass(probs, forget_classes)
                loss = tf.reduce_mean(tf.nn.relu(mass - cfg.clamp_threshold) ** 2)
            gradients = tape.gradient(loss, model.trainable_variables)
            gradients, _ = tf.clip_by_global_norm(gradients, cfg.gradient_clip_norm)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return model

def masked_distribution(
    output: tf.Tensor,
    output_is_logits: bool,
    forget_classes: Sequence[int],
    temperature: float,
) -> tf.Tensor:
    probs = output_to_probs(output, output_is_logits, temperature)
    mask = tf.ones(tf.shape(probs)[-1], dtype=tf.float32)
    indices = tf.reshape(tf.convert_to_tensor(forget_classes, dtype=tf.int32), [-1, 1])
    mask = tf.tensor_scatter_nd_update(mask, indices, tf.zeros(len(forget_classes), tf.float32))
    probs = probs * mask
    return probs / tf.maximum(tf.reduce_sum(probs, axis=-1, keepdims=True), 1e-7)

def categorical_ce_from_output(targets: tf.Tensor, output: tf.Tensor, output_is_logits: bool) -> tf.Tensor:
    if output_is_logits:
        return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(targets, output, from_logits=True))
    return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(targets, tf.clip_by_value(output, 1e-7, 1.0), from_logits=False))

# =============================================================================
# Batch Mixing Utilities
# =============================================================================
def mixup_batch(images: tf.Tensor, labels: tf.Tensor, num_classes: int, alpha: float) -> Tuple[tf.Tensor, tf.Tensor]:
    labels_one_hot = tf.one_hot(labels, num_classes, dtype=tf.float32)
    if alpha <= 0.0:
        return images, labels_one_hot
    gamma_a = tf.random.gamma([], alpha)
    gamma_b = tf.random.gamma([], alpha)
    lam = gamma_a / (gamma_a + gamma_b)
    permutation = tf.random.shuffle(tf.range(tf.shape(images)[0]))
    mixed_images = lam * images + (1.0 - lam) * tf.gather(images, permutation)
    mixed_labels = lam * labels_one_hot + (1.0 - lam) * tf.gather(labels_one_hot, permutation)
    return mixed_images, mixed_labels

# =============================================================================
# Unlearning Metrics and Gradient Utilities
# =============================================================================
def forgot_mass(probs: tf.Tensor, forget_classes: Sequence[int]) -> tf.Tensor:
    selected = tf.gather(probs, tf.convert_to_tensor(forget_classes, dtype=tf.int32), axis=1)
    return tf.reduce_sum(selected, axis=1)

def retained_entropy(probs: tf.Tensor, forget_classes: Sequence[int]) -> tf.Tensor:
    mask = tf.ones(tf.shape(probs)[-1], dtype=tf.float32)
    indices = tf.reshape(tf.convert_to_tensor(forget_classes, dtype=tf.int32), [-1, 1])
    mask = tf.tensor_scatter_nd_update(mask, indices, tf.zeros(len(forget_classes), tf.float32))
    retained = probs * mask
    retained = retained / tf.maximum(tf.reduce_sum(retained, axis=1, keepdims=True), 1e-7)
    retained = tf.clip_by_value(retained, 1e-7, 1.0)
    return -tf.reduce_sum(retained * tf.math.log(retained), axis=1)

def gradient_global_norm(gradients: Sequence[Optional[tf.Tensor]]) -> tf.Tensor:
    valid = [tf.cast(g, tf.float32) for g in gradients if g is not None]
    return tf.linalg.global_norm(valid) if valid else tf.constant(0.0, tf.float32)

# =============================================================================
# Logit Surgery
# =============================================================================
def apply_logit_surgery(
    model: tf.keras.Model,
    num_classes: int,
    forget_classes: Sequence[int],
    shift: float,
) -> None:
    classifier = classifier_layer(model, num_classes)
    weights = classifier.get_weights()
    if not weights:
        raise ValueError("Classifier layer has no weights.")
    kernel = weights[0].copy()
    kernel[:, list(forget_classes)] *= 0.25
    if len(weights) == 2:
        bias = weights[1].copy()
        bias[list(forget_classes)] -= shift
        classifier.set_weights([kernel, bias])
    else:
        classifier.set_weights([kernel])
