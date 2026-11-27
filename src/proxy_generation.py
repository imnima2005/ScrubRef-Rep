import numpy as np
import tensorflow as tf

from typing import Dict, List, Tuple, Sequence
from pathlib import Path

import json
import math
import gc

from src.data_loader import (
    DataBundle,
    ExperimentConfig
)

from src.utils import (
    set_global_determinism,
    release_memory
)

from src.models import (
    output_to_logits,
    output_to_probs
)

# =============================================================================
# Proxy Target Utilities
# =============================================================================
def balanced_proxy_targets(forget_classes: Sequence[int], count: int) -> np.ndarray:
    classes = np.asarray(forget_classes, dtype=np.int64)
    return np.resize(classes, count)

# =============================================================================
# Class Proxy Generation Pipeline
# =============================================================================
def generate_class_proxies(
    teacher: tf.keras.Model,
    bundle: DataBundle,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    cfg: ExperimentConfig,
    seed: int,
    cache_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as cached:
            images = cached["images"].astype(np.float32, copy=False)
            labels = cached["labels"].astype(np.int64, copy=False)
            metadata = json.loads(str(cached["metadata"].item()))
        print("Reusing completed proxies:", cache_path)
        return images, labels, metadata

    set_global_determinism(seed)
    teacher.trainable = False
    batch_dir = cache_path.parent / "proxy_batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    target_schedule = balanced_proxy_targets(forget_classes, cfg.proxy_count)
    total_batches = math.ceil(cfg.proxy_count / cfg.proxy_batch_size)

    for batch_index in range(total_batches):
        start = batch_index * cfg.proxy_batch_size
        end = min(cfg.proxy_count, start + cfg.proxy_batch_size)
        batch_path = batch_dir / f"batch_{batch_index:04d}.npz"
        if batch_path.exists():
            print(f"Proxy batch {batch_index + 1}/{total_batches}: cached")
            continue

        targets_np = target_schedule[start:end]
        targets = tf.convert_to_tensor(targets_np, dtype=tf.int64)
        images = tf.Variable(
            tf.random.uniform((len(targets_np),) + bundle.input_shape, 0.0, 255.0, seed=seed + start)
        )
        optimizer = tf.keras.optimizers.Adam(cfg.proxy_lr)
        executed_steps = 0
        mean_target_probability = 0.0

        for step_index in range(cfg.proxy_steps):
            with tf.GradientTape() as tape:
                output = teacher(images, training=False)
                logits = output_to_logits(output, output_is_logits)
                class_loss = tf.reduce_mean(
                    tf.keras.losses.sparse_categorical_crossentropy(targets, logits, from_logits=True)
                )
                normalized = images / 255.0
                tv_loss = tf.reduce_mean(tf.image.total_variation(normalized))
                l2_loss = tf.reduce_mean(tf.square(normalized - 0.5))
                loss = class_loss + cfg.proxy_tv_weight * tv_loss + cfg.proxy_l2_weight * l2_loss
            gradients = tape.gradient(loss, images)
            optimizer.apply_gradients([(gradients, images)])
            images.assign(tf.clip_by_value(images, 0.0, 255.0))
            executed_steps = step_index + 1

            should_check = (
                executed_steps >= cfg.proxy_min_steps
                and executed_steps % cfg.proxy_check_every == 0
            )
            if should_check:
                probabilities = output_to_probs(teacher(images, training=False), output_is_logits)
                selected = tf.gather_nd(
                    probabilities,
                    tf.stack([tf.range(len(targets_np), dtype=tf.int64), targets], axis=1),
                )
                mean_target_probability = float(tf.reduce_mean(selected).numpy())
                if mean_target_probability >= cfg.proxy_target_probability:
                    break

        probabilities = output_to_probs(teacher(images, training=False), output_is_logits).numpy()
        selected_probabilities = probabilities[np.arange(len(targets_np)), targets_np]
        np.savez_compressed(
            batch_path,
            images=images.numpy().astype(np.float32),
            labels=targets_np.astype(np.int64),
            target_probabilities=selected_probabilities.astype(np.float32),
            executed_steps=np.asarray([executed_steps], dtype=np.int64),
        )
        print(
            f"Proxy batch {batch_index + 1}/{total_batches}: "
            f"steps={executed_steps}, mean_target_p={selected_probabilities.mean():.4f}"
        )
        del images, optimizer, probabilities, selected_probabilities
        release_memory(clear_session=False)

    all_images: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_probabilities: List[np.ndarray] = []
    all_steps: List[int] = []
    for batch_index in range(total_batches):
        batch_path = batch_dir / f"batch_{batch_index:04d}.npz"
        if not batch_path.exists():
            raise RuntimeError(f"Missing proxy batch checkpoint: {batch_path}")
        with np.load(batch_path) as cached:
            all_images.append(cached["images"].astype(np.float32, copy=False))
            all_labels.append(cached["labels"].astype(np.int64, copy=False))
            all_probabilities.append(cached["target_probabilities"].astype(np.float32, copy=False))
            all_steps.append(int(cached["executed_steps"][0]))

    proxy_images = np.concatenate(all_images, axis=0)[:cfg.proxy_count]
    proxy_labels = np.concatenate(all_labels, axis=0)[:cfg.proxy_count]
    target_probabilities = np.concatenate(all_probabilities, axis=0)[:cfg.proxy_count]
    metadata = {
        "mean_target_probability": float(np.mean(target_probabilities)),
        "min_target_probability": float(np.min(target_probabilities)),
        "max_target_probability": float(np.max(target_probabilities)),
        "count": float(len(proxy_images)),
        "mean_optimization_steps": float(np.mean(all_steps)),
        "total_batches": float(total_batches),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        images=proxy_images,
        labels=proxy_labels,
        metadata=json.dumps(metadata),
    )
    print("Completed proxy set:", metadata)
    return proxy_images, proxy_labels, metadata

# =============================================================================
# UNSIR Error-Maximizing Noise Generation
# =============================================================================
def generate_unsir_error_maximizing_noise(
    teacher: tf.keras.Model,
    bundle: DataBundle,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    count: int,
    steps: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate UNSIR noise in tiny batches to avoid EfficientNet activation OOM."""
    set_global_determinism(seed)
    teacher.trainable = False
    targets_np = balanced_proxy_targets(forget_classes, count)
    base_name = str(bundle.name).replace("_materialized", "")
    if base_name == "cifar100":
        micro_batch = 4
    elif base_name in {"imagewoof", "imagenet100"}:
        micro_batch = 2
    else:
        micro_batch = 16

    noise_parts: List[np.ndarray] = []
    label_parts: List[np.ndarray] = []
    total_batches = math.ceil(count / micro_batch)

    for batch_index, start in enumerate(range(0, count, micro_batch), start=1):
        end = min(start + micro_batch, count)
        local_targets_np = targets_np[start:end]
        local_targets = tf.convert_to_tensor(local_targets_np, dtype=tf.int64)
        stateless_seed = tf.constant([seed, batch_index], dtype=tf.int32)
        initial = tf.random.stateless_normal(
            (end - start,) + bundle.input_shape,
            seed=stateless_seed,
            mean=127.5,
            stddev=40.0,
            dtype=tf.float32,
        )
        noise = tf.Variable(initial)
        optimizer = tf.keras.optimizers.Adam(1.0)

        for _ in range(steps):
            with tf.GradientTape() as tape:
                output = teacher(noise, training=False)
                logits = output_to_logits(output, output_is_logits)
                ce = tf.reduce_mean(
                    tf.keras.losses.sparse_categorical_crossentropy(
                        local_targets,
                        logits,
                        from_logits=True,
                    )
                )
                regularizer = 1e-6 * tf.reduce_mean(tf.square(noise - 127.5))
                objective = -ce + regularizer
            gradient = tape.gradient(objective, noise)
            optimizer.apply_gradients([(gradient, noise)])
            noise.assign(tf.clip_by_value(noise, 0.0, 255.0))

        noise_parts.append(noise.numpy().astype(np.float32, copy=False))
        label_parts.append(local_targets_np.astype(np.int64, copy=False))
        print(
            f"UNSIR noise batch {batch_index}/{total_batches} complete "
            f"(size={end - start}, steps={steps})"
        )
        del optimizer, noise, initial, local_targets
        gc.collect()

    return np.concatenate(noise_parts, axis=0), np.concatenate(label_parts, axis=0)