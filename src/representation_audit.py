from typing import Dict, List, Tuple, Sequence, Optional
from pathlib import Path

import math
import traceback

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from src.data_loader import (
    DataBundle,
    UnlearningSplit,
    make_dataset,
    load_dataset,
)

from src.config import ExperimentConfig
from src.training import TrainingContext

from src.utils import (
    method_model_path,
    reset_tensorflow,
    load_saved_model,
    release_memory, 
    seed_dir,
    load_original_metadata,
    set_stage_status,
    atomic_write_dataframe
)

from src.metrics import (
    predict_probabilities,
)

from src.models import (
    build_feature_model
)

V7_AUDIT_VERSION = 7
V7_RETRAIN_EXTRA_EPOCHS = 10
V7_RETRAIN_PHASE2_LR = 2e-4

# =============================================================================
# Deterministic Sampling Utilities
# =============================================================================
def stratified_indices(labels: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if len(labels) <= limit:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    unique = np.unique(labels)
    per_class = max(1, limit // len(unique))
    selected: List[int] = []
    for class_id in unique:
        candidates = np.where(labels == class_id)[0]
        count = min(per_class, len(candidates))
        selected.extend(rng.choice(candidates, count, replace=False).tolist())
    if len(selected) < limit:
        remaining = np.setdiff1d(np.arange(len(labels)), np.asarray(selected), assume_unique=False)
        extra = rng.choice(remaining, min(limit - len(selected), len(remaining)), replace=False)
        selected.extend(extra.tolist())
    return np.asarray(selected[:limit], dtype=np.int64)

# =============================================================================
# Feature Extraction
# =============================================================================
def extract_features(
    model: tf.keras.Model,
    items: np.ndarray,
    labels: np.ndarray,
    bundle: DataBundle,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    feature_model = build_feature_model(model, bundle.num_classes)
    ds = make_dataset(items, labels, bundle, ctx, cfg, batch_size, False, False, False, seed)
    features: List[np.ndarray] = []
    labels_out: List[np.ndarray] = []
    for xb, yb in ds:
        feat = tf.cast(feature_model(xb, training=False), tf.float32)
        feat = tf.reshape(feat, [tf.shape(feat)[0], -1])
        features.append(feat.numpy())
        labels_out.append(yb.numpy())
    features_array = np.concatenate(features).astype(np.float32, copy=False)
    labels_array = np.concatenate(labels_out).astype(np.int64, copy=False)
    del feature_model, features, labels_out
    release_memory(clear_session=False)
    return features_array, labels_array

# =============================================================================
# Representation Similarity Metrics
# =============================================================================
def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    k = x @ x.T
    l = y @ y.T
    n = k.shape[0]
    h = np.eye(n) - np.ones((n, n), dtype=np.float64) / n
    kc = h @ k @ h
    lc = h @ l @ h
    numerator = float(np.sum(kc * lc))
    denominator = math.sqrt(float(np.sum(kc * kc)) * float(np.sum(lc * lc)))
    return numerator / max(denominator, 1e-12)

def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1.0)
    q = np.clip(q, 1e-7, 1.0)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * (np.log(p) - np.log(m)), axis=1)
    kl_qm = np.sum(q * (np.log(q) - np.log(m)), axis=1)
    return float(np.mean(0.5 * (kl_pm + kl_qm)))

# =============================================================================
# Representation Probe Evaluation
# =============================================================================
def representation_probe_metrics(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    forget_classes: Sequence[int],
) -> Dict[str, float]:
    train_features = np.asarray(train_features, dtype=np.float32)
    test_features = np.asarray(test_features, dtype=np.float32)

    linear_probe = make_pipeline(
        StandardScaler(copy=True),
        SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=500,
            tol=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    )
    linear_probe.fit(train_features, train_labels)
    linear_pred = linear_probe.predict(test_features)

    knn = make_pipeline(
        StandardScaler(copy=True),
        KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            algorithm="brute",
            n_jobs=-1,
        ),
    )
    knn.fit(train_features, train_labels)
    knn_pred = knn.predict(test_features)

    forget_mask = np.isin(test_labels, np.asarray(forget_classes))
    retain_mask = ~forget_mask
    metrics = {
        "linear_probe_overall_accuracy": float(accuracy_score(test_labels, linear_pred)),
        "linear_probe_forgotten_accuracy": float(accuracy_score(test_labels[forget_mask], linear_pred[forget_mask])),
        "linear_probe_retained_accuracy": float(accuracy_score(test_labels[retain_mask], linear_pred[retain_mask])),
        "knn_overall_accuracy": float(accuracy_score(test_labels, knn_pred)),
        "knn_forgotten_accuracy": float(accuracy_score(test_labels[forget_mask], knn_pred[forget_mask])),
        "knn_retained_accuracy": float(accuracy_score(test_labels[retain_mask], knn_pred[retain_mask])),
    }
    del linear_probe, knn, linear_pred, knn_pred
    release_memory(clear_session=False)
    return metrics

# =============================================================================
# Representation Methods and Artifact Utilities
# =============================================================================
def v7_representation_methods(cfg: ExperimentConfig) -> Tuple[str, ...]:
    return tuple(dict.fromkeys((*cfg.representation_methods, "retain_finetune")))

def representation_index_path(cfg: ExperimentConfig, seed: int) -> Path:
    return seed_dir(cfg, seed) / "features" / f"audit_indices_v{V7_AUDIT_VERSION}.npz"

def ensure_representation_indices(cfg: ExperimentConfig, bundle: DataBundle, seed: int) -> Dict[str, np.ndarray]:
    path = representation_index_path(cfg, seed)
    if path.exists():
        with np.load(path) as cached:
            version = int(cached["audit_version"][0]) if "audit_version" in cached.files else 0
            if version == V7_AUDIT_VERSION:
                return {
                    name: cached[name].astype(np.int64, copy=False)
                    for name in ("train_idx", "test_idx", "cka_idx")
                }

    forget_classes = np.asarray(cfg.forget_classes_by_dataset[cfg.dataset], dtype=np.int64)
    base_train = stratified_indices(bundle.train_labels, cfg.probe_train_limit, seed)
    base_test = stratified_indices(bundle.test_labels, cfg.probe_test_limit, seed + 1)
    base_cka = stratified_indices(bundle.test_labels, cfg.cka_sample_limit, seed + 2)

    forgotten_train = np.flatnonzero(np.isin(bundle.train_labels, forget_classes))
    forgotten_test = np.flatnonzero(np.isin(bundle.test_labels, forget_classes))

    indices = {
        "train_idx": np.unique(np.concatenate([base_train, forgotten_train])).astype(np.int64),
        "test_idx": np.unique(np.concatenate([base_test, forgotten_test])).astype(np.int64),
        "cka_idx": np.unique(np.concatenate([base_cka, forgotten_test])).astype(np.int64),
    }
    np.savez_compressed(
        path,
        **indices,
        audit_version=np.asarray([V7_AUDIT_VERSION], dtype=np.int64),
        forgotten_train_count=np.asarray([len(forgotten_train)], dtype=np.int64),
        forgotten_test_count=np.asarray([len(forgotten_test)], dtype=np.int64),
    )
    print({
        "audit_version": V7_AUDIT_VERSION,
        "train_probe_count": len(indices["train_idx"]),
        "test_probe_count": len(indices["test_idx"]),
        "cka_count": len(indices["cka_idx"]),
        "forgotten_train_included": len(forgotten_train),
        "forgotten_test_included": len(forgotten_test),
    })
    return indices

def representation_artifacts_are_v7(feature_path: Path, probability_path: Path) -> bool:
    if not feature_path.exists() or not probability_path.exists():
        return False
    try:
        with np.load(feature_path) as data:
            if "audit_version" not in data.files:
                return False
            return int(data["audit_version"][0]) == V7_AUDIT_VERSION
    except Exception:
        return False

# =============================================================================
# Representation Extraction
# =============================================================================
def extract_representation_for_method(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    method: str,
    force: bool = False,
) -> Path:
    run_dir = seed_dir(cfg, seed)
    model_path = method_model_path(run_dir, method)
    if not model_path.exists():
        raise FileNotFoundError(f"Method model is missing: {model_path}")
    feature_path = run_dir / "features" / f"{method}.npz"
    probability_path = run_dir / "features" / f"{method}_probs.npz"
    if representation_artifacts_are_v7(feature_path, probability_path) and not force:
        print(f"[features][{method}][seed={seed}] v7 cached")
        return feature_path
    if feature_path.exists() or probability_path.exists():
        print(f"[features][{method}][seed={seed}] stale pre-v7 artifacts detected; rebuilding")

    reset_tensorflow(seed)
    bundle = load_dataset(cfg)
    indices = ensure_representation_indices(cfg, bundle, seed)
    original_metadata = load_original_metadata(cfg)
    output_is_logits = bool(original_metadata["output_is_logits"])
    model = load_saved_model(model_path)
    set_stage_status(cfg, seed, f"features_{method}", "running")
    try:
        train_features, train_labels = extract_features(
            model,
            bundle.train_items[indices["train_idx"]],
            bundle.train_labels[indices["train_idx"]],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        test_features, test_labels = extract_features(
            model,
            bundle.test_items[indices["test_idx"]],
            bundle.test_labels[indices["test_idx"]],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        cka_features, cka_labels = extract_features(
            model,
            bundle.test_items[indices["cka_idx"]],
            bundle.test_labels[indices["cka_idx"]],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        probabilities, probability_labels = predict_probabilities(
            model,
            bundle.test_items[indices["cka_idx"]],
            bundle.test_labels[indices["cka_idx"]],
            bundle,
            cfg,
            ctx,
            output_is_logits,
            cfg.eval_batch_size,
            seed,
        )
        np.savez_compressed(
            feature_path,
            train_features=train_features.astype(np.float32, copy=False),
            train_labels=train_labels,
            test_features=test_features.astype(np.float32, copy=False),
            test_labels=test_labels,
            cka_features=cka_features.astype(np.float32, copy=False),
            cka_labels=cka_labels,
            audit_version=np.asarray([V7_AUDIT_VERSION], dtype=np.int64),
            forgotten_train_count=np.asarray([np.sum(np.isin(train_labels, cfg.forget_classes_by_dataset[cfg.dataset]))], dtype=np.int64),
            forgotten_test_count=np.asarray([np.sum(np.isin(test_labels, cfg.forget_classes_by_dataset[cfg.dataset]))], dtype=np.int64),
        )
        np.savez_compressed(
            probability_path,
            probabilities=probabilities.astype(np.float32, copy=False),
            labels=probability_labels,
            audit_version=np.asarray([V7_AUDIT_VERSION], dtype=np.int64),
        )
        set_stage_status(cfg, seed, f"features_{method}", "complete")
        print(f"[features][{method}][seed={seed}] complete")
    except Exception as exc:
        set_stage_status(cfg, seed, f"features_{method}", "failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        release_memory(clear_session=True)
    return feature_path

def extract_representation_group(
    methods: Sequence[str],
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seeds: Optional[Sequence[int]] = None,
) -> None:
    for seed in tuple(seeds or cfg.seeds):
        for method in methods:
            extract_representation_for_method(cfg, ctx, seed, method)

# =============================================================================
# Representation Audit Pipeline
# =============================================================================
def compute_representation_metrics_for_seed(
    cfg: ExperimentConfig,
    seed: int,
    force: bool = False,
) -> Path:
    run_dir = seed_dir(cfg, seed)
    output_path = run_dir / "representation_metrics.csv"
    required_methods = v7_representation_methods(cfg)
    if output_path.exists() and not force:
        cached = pd.read_csv(output_path)
        cached_methods = set(cached.get("method", pd.Series(dtype=str)).astype(str))
        cache_is_v7 = (
            "audit_version" in cached.columns
            and not cached.empty
            and bool(np.all(cached["audit_version"].astype(int) == V7_AUDIT_VERSION))
            and set(required_methods).issubset(cached_methods)
        )
        if cache_is_v7:
            print("Representation metrics v7 cached:", output_path)
            return output_path
        print("Stale representation metrics detected; rebuilding:", output_path)

    feature_paths = {
        method: run_dir / "features" / f"{method}.npz"
        for method in required_methods
        if (run_dir / "features" / f"{method}.npz").exists()
    }
    probability_paths = {
        method: run_dir / "features" / f"{method}_probs.npz"
        for method in required_methods
        if (run_dir / "features" / f"{method}_probs.npz").exists()
    }
    if "original" not in feature_paths or "retrained" not in feature_paths:
        raise RuntimeError("Original and retrained feature files are required.")

    with np.load(feature_paths["original"]) as data:
        original_features = data["cka_features"].astype(np.float32, copy=True)
    with np.load(feature_paths["retrained"]) as data:
        retrained_features = data["cka_features"].astype(np.float32, copy=True)
    with np.load(probability_paths["retrained"]) as data:
        retrained_probs = data["probabilities"].astype(np.float32, copy=True)
        labels = data["labels"].astype(np.int64, copy=True)

    forget_classes = cfg.forget_classes_by_dataset[cfg.dataset]
    forget_mask = np.isin(labels, np.asarray(forget_classes))
    retain_mask = ~forget_mask
    rows: List[Dict[str, object]] = []

    for method, feature_path in feature_paths.items():
        print(f"Representation metrics: method={method}, seed={seed}")
        with np.load(feature_path) as data:
            train_features = data["train_features"].astype(np.float32, copy=True)
            train_labels = data["train_labels"].astype(np.int64, copy=True)
            test_features = data["test_features"].astype(np.float32, copy=True)
            test_labels = data["test_labels"].astype(np.int64, copy=True)
            method_features = data["cka_features"].astype(np.float32, copy=True)

        probe = representation_probe_metrics(
            train_features,
            train_labels,
            test_features,
            test_labels,
            forget_classes,
        )
        forgotten_test_count = int(np.sum(np.isin(test_labels, np.asarray(forget_classes))))
        row: Dict[str, object] = {
            "seed": seed,
            "method": method,
            "audit_version": V7_AUDIT_VERSION,
            "probe_test_forgotten_count": forgotten_test_count,
            "cka_to_original": linear_cka(method_features, original_features),
            "cka_to_retrained": linear_cka(method_features, retrained_features),
            **probe,
        }
        if method in probability_paths:
            with np.load(probability_paths[method]) as data:
                method_probs = data["probabilities"].astype(np.float32, copy=True)
            row.update({
                "js_to_retrained_all": jensen_shannon_divergence(method_probs, retrained_probs),
                "js_to_retrained_retain": jensen_shannon_divergence(
                    method_probs[retain_mask], retrained_probs[retain_mask]
                ),
                "js_to_retrained_forget": jensen_shannon_divergence(
                    method_probs[forget_mask], retrained_probs[forget_mask]
                ),
                "prediction_disagreement_to_retrained": float(
                    np.mean(method_probs.argmax(axis=1) != retrained_probs.argmax(axis=1))
                ),
            })
            del method_probs
        rows.append(row)
        del train_features, train_labels, test_features, test_labels, method_features, probe
        release_memory(clear_session=False)

    atomic_write_dataframe(output_path, pd.DataFrame(rows))
    set_stage_status(cfg, seed, "representation_metrics", "complete", method_count=len(rows))
    release_memory(clear_session=True)
    print("Saved:", output_path)
    return output_path

def run_representation_audit(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    run_dir: Path,
    bundle: DataBundle,
    split: UnlearningSplit,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    seed: int,
) -> None:
    train_idx = stratified_indices(bundle.train_labels, cfg.probe_train_limit, seed)
    test_idx = stratified_indices(bundle.test_labels, cfg.probe_test_limit, seed + 1)
    cka_idx = stratified_indices(bundle.test_labels, cfg.cka_sample_limit, seed + 2)

    feature_paths: Dict[str, Path] = {}
    probability_paths: Dict[str, Path] = {}
    for method in cfg.representation_methods:
        path = method_model_path(run_dir, method)
        if not path.exists():
            continue
        reset_tensorflow(seed)
        model = load_saved_model(path)
        train_features, train_labels = extract_features(
            model,
            bundle.train_items[train_idx],
            bundle.train_labels[train_idx],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        test_features, test_labels = extract_features(
            model,
            bundle.test_items[test_idx],
            bundle.test_labels[test_idx],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        cka_features, cka_labels = extract_features(
            model,
            bundle.test_items[cka_idx],
            bundle.test_labels[cka_idx],
            bundle,
            cfg,
            ctx,
            cfg.eval_batch_size,
            seed,
        )
        probs, prob_labels = predict_probabilities(
            model,
            bundle.test_items[cka_idx],
            bundle.test_labels[cka_idx],
            bundle,
            cfg,
            ctx,
            output_is_logits,
            cfg.eval_batch_size,
            seed,
        )
        feature_path = run_dir / "features" / f"{method}.npz"
        probability_path = run_dir / "features" / f"{method}_probs.npz"
        np.savez_compressed(
            feature_path,
            train_features=train_features.astype(np.float32, copy=False),
            train_labels=train_labels,
            test_features=test_features.astype(np.float32, copy=False),
            test_labels=test_labels,
            cka_features=cka_features.astype(np.float32, copy=False),
            cka_labels=cka_labels,
        )
        np.savez_compressed(
            probability_path,
            probabilities=probs.astype(np.float32, copy=False),
            labels=prob_labels,
        )
        feature_paths[method] = feature_path
        probability_paths[method] = probability_path
        del (
            model,
            train_features,
            train_labels,
            test_features,
            test_labels,
            cka_features,
            cka_labels,
            probs,
            prob_labels,
        )
        release_memory(clear_session=True)

    if "original" not in feature_paths or "original" not in probability_paths:
        raise RuntimeError("Representation audit requires the saved original model.")

    with np.load(feature_paths["original"]) as data:
        original_features = data["cka_features"].astype(np.float32, copy=True)
    retrained_features = None
    retrained_probs = None
    if "retrained" in feature_paths:
        with np.load(feature_paths["retrained"]) as data:
            retrained_features = data["cka_features"].astype(np.float32, copy=True)
    if "retrained" in probability_paths:
        with np.load(probability_paths["retrained"]) as data:
            retrained_probs = data["probabilities"].astype(np.float32, copy=True)
    with np.load(probability_paths["original"]) as data:
        labels = data["labels"].astype(np.int64, copy=True)

    forget_mask = np.isin(labels, np.asarray(forget_classes))
    retain_mask = ~forget_mask

    rows: List[Dict[str, object]] = []
    for method, feature_path in feature_paths.items():
        with np.load(feature_path) as data:
            train_features = data["train_features"].astype(np.float32, copy=True)
            train_labels = data["train_labels"].astype(np.int64, copy=True)
            test_features = data["test_features"].astype(np.float32, copy=True)
            test_labels = data["test_labels"].astype(np.int64, copy=True)
            method_features = data["cka_features"].astype(np.float32, copy=True)

        probe = representation_probe_metrics(
            train_features,
            train_labels,
            test_features,
            test_labels,
            forget_classes,
        )
        row: Dict[str, object] = {
            "seed": seed,
            "method": method,
            "cka_to_original": linear_cka(method_features, original_features),
            **probe,
        }
        if retrained_features is not None:
            row["cka_to_retrained"] = linear_cka(method_features, retrained_features)
        if retrained_probs is not None and method in probability_paths:
            with np.load(probability_paths[method]) as data:
                method_probs = data["probabilities"].astype(np.float32, copy=True)
            row["js_to_retrained_all"] = jensen_shannon_divergence(method_probs, retrained_probs)
            row["js_to_retrained_retain"] = jensen_shannon_divergence(
                method_probs[retain_mask], retrained_probs[retain_mask]
            )
            row["js_to_retrained_forget"] = jensen_shannon_divergence(
                method_probs[forget_mask], retrained_probs[forget_mask]
            )
            row["prediction_disagreement_to_retrained"] = float(
                np.mean(method_probs.argmax(axis=1) != retrained_probs.argmax(axis=1))
            )
            del method_probs
        rows.append(row)
        del train_features, train_labels, test_features, test_labels, method_features, probe
        release_memory(clear_session=False)

    pd.DataFrame(rows).to_csv(run_dir / "representation_metrics.csv", index=False)
    del original_features, retrained_features, retrained_probs, labels, train_idx, test_idx, cka_idx
    release_memory(clear_session=True)