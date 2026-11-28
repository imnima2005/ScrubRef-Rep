from typing import Dict, List, Sequence, Tuple, Optional
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone, time
from IPython.display import display

import json
import time
import shutil
import math
import traceback

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data_loader import (
    UnlearningSplit,
    DataBundle,
    load_dataset,
    make_unlearning_split,
)

from src.config import ExperimentConfig
from src.models import clone_with_weights

from src.baselines.simple import (
    retrain_baseline,
    logit_clamp_baseline,
    head_reset_baseline,
    retain_finetune_baseline,
)
from src.baselines.distillation import (
    bad_teacher_baseline,
    scrub_baseline
)
from src.baselines.ssd import ssd_baseline
from src.baselines.unsir import unsir_baseline

from src.scrubref import scrubref_train

from src.utils import (
    reset_tensorflow, 
    release_memory, 
    method_model_path, 
    seed_dir, 
    load_saved_model,
    atomic_write_json,
    set_stage_status,
    experiment_dir,
    config_fingerprint,
    method_stage_dir,
    method_metric_path,
    load_original_metadata,
    atomic_write_dataframe,
    utc_now,
    stage_status_path
)

from src.training import load_or_train_original, TrainingContext
from src.proxy_generation import generate_class_proxies
from src.representation_audit import (
    stratified_indices, 
    extract_features,
    representation_probe_metrics,
    linear_cka,
    jensen_shannon_divergence
)

from src.metrics import (
    predict_probabilities,
    peak_gpu_memory_mb,
    evaluate_membership_inference,
    evaluate_utility,
)

V7_AUDIT_VERSION = 7
V7_RETRAIN_EXTRA_EPOCHS = 10
V7_RETRAIN_PHASE2_LR = 2e-4

# =============================================================================
# Method Construction
# =============================================================================
def build_method(
    method: str,
    original: tf.keras.Model,
    split: UnlearningSplit,
    bundle: DataBundle,
    proxies: np.ndarray,
    proxy_labels: np.ndarray,
    forget_classes: Sequence[int],
    output_is_logits: bool,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
) -> Tuple[tf.keras.Model, Dict[str, float]]:
    metadata: Dict[str, float] = {}
    if method == "original":
        return original, metadata
    if method == "retrained":
        return retrain_baseline(original, split, bundle, output_is_logits, cfg, seed, ctx), metadata
    if method == "logit_clamp":
        return logit_clamp_baseline(original, bundle, forget_classes, shift=20.0), metadata
    if method == "head_reset":
        return head_reset_baseline(original, split, bundle, output_is_logits, cfg, seed, ctx), metadata
    if method == "retain_finetune":
        return retain_finetune_baseline(original, split, bundle, output_is_logits, cfg, seed, ctx), metadata
    if method == "scrubref_head":
        return scrubref_train(
            original, split, bundle, proxies, proxy_labels, forget_classes, output_is_logits, cfg, ctx, seed, False
        )
    if method == "scrubref_rep":
        return scrubref_train(
            original, split, bundle, proxies, proxy_labels, forget_classes, output_is_logits, cfg, ctx, seed, True
        )
    if method == "unsir":
        return unsir_baseline(original, split, bundle, forget_classes, output_is_logits, cfg, ctx, seed), metadata
    if method == "bad_teacher":
        return bad_teacher_baseline(original, split, bundle, output_is_logits, cfg, ctx, seed), metadata
    if method == "scrub":
        return scrub_baseline(original, split, bundle, output_is_logits, cfg, ctx, seed), metadata
    if method == "ssd":
        return ssd_baseline(original, split, bundle, output_is_logits, cfg, ctx, seed), metadata
    raise ValueError(f"Unknown method: {method}")

# =============================================================================
# Per-Seed Experiment Pipeline
# =============================================================================
def prepare_seed(cfg: ExperimentConfig, ctx:TrainingContext, seed: int, force_proxy: bool = False) -> Dict[str, Path]:
    reset_tensorflow(seed)
    run_dir = seed_dir(cfg, seed)
    for subdir in ("models", "metrics", "status", "stages", "features", "figures", "proxies"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", asdict(cfg))
    set_stage_status(cfg, seed, "prepare", "running")

    bundle = load_dataset(cfg)
    if not bundle.path_mode and bundle.train_items.dtype != np.uint8:
        raise RuntimeError("CIFAR arrays must remain uint8 in RAM.")

    original, output_is_logits, original_source = load_or_train_original(cfg, ctx, bundle, seed, run_dir)
    shared_dir = experiment_dir(cfg) / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    shared_original = shared_dir / "original.keras"
    if not shared_original.exists():
        source = Path(original_source)
        if source.suffix == ".keras":
            shutil.copy2(source, shared_original)
        else:
            original.save(shared_original)
    atomic_write_json(shared_dir / "original_metadata.json", {
        "source": original_source,
        "output_is_logits": bool(output_is_logits),
        "dataset": cfg.dataset,
        "config_fingerprint": config_fingerprint(cfg),
    })

    proxy_path = run_dir / "proxies" / "proxies.npz"
    if force_proxy and proxy_path.exists():
        proxy_path.unlink()
    proxies, proxy_labels, proxy_metadata = generate_class_proxies(
        original,
        bundle,
        cfg.forget_classes_by_dataset[cfg.dataset],
        output_is_logits,
        cfg,
        seed,
        proxy_path,
    )
    atomic_write_json(run_dir / "proxies" / "proxy_metadata.json", proxy_metadata)
    set_stage_status(
        cfg,
        seed,
        "prepare",
        "complete",
        proxy_count=len(proxy_labels),
        output_is_logits=bool(output_is_logits),
    )
    del original, bundle, proxies, proxy_labels
    release_memory(clear_session=True)
    return {"run_dir": run_dir, "proxy_path": proxy_path, "original_path": shared_original}

def prepare_all_seeds(cfg: ExperimentConfig, ctx:TrainingContext, seeds: Optional[Sequence[int]] = None) -> None:
    selected = tuple(seeds or cfg.seeds)
    for seed in selected:
        print("\n" + "=" * 90)
        print(f"Preparing {cfg.dataset}, seed={seed}")
        print("=" * 90)
        prepare_seed(cfg, ctx, seed)

####################
def parameter_change_statistics_from_weights(
    original_weights: Sequence[np.ndarray],
    changed_weights: Sequence[np.ndarray],
    tolerance: float = 1e-7,
) -> Dict[str, float]:
    if len(original_weights) != len(changed_weights):
        return {
            "changed_parameter_fraction": float("nan"),
            "relative_l2_parameter_change": float("nan"),
        }
    total = 0
    changed_count = 0
    squared_delta = 0.0
    squared_original = 0.0
    for before, after in zip(original_weights, changed_weights):
        before64 = np.asarray(before, dtype=np.float64)
        after64 = np.asarray(after, dtype=np.float64)
        delta = after64 - before64
        total += delta.size
        changed_count += int(np.count_nonzero(np.abs(delta) > tolerance))
        squared_delta += float(np.sum(delta ** 2))
        squared_original += float(np.sum(before64 ** 2))
    return {
        "changed_parameter_fraction": float(changed_count / max(total, 1)),
        "relative_l2_parameter_change": float(
            math.sqrt(squared_delta) / max(math.sqrt(squared_original), 1e-12)
        ),
    }

def method_artifact_quality_issue(
    method: str,
    utility_path: Path,
) -> Optional[str]:
    if method != "scrub" or not utility_path.exists():
        return None
    try:
        utility = pd.read_csv(utility_path)
        if utility.empty:
            return "empty utility file"
        retained = float(utility.iloc[0]["retained_accuracy"])
        overall = float(utility.iloc[0]["overall_accuracy"])
        if retained < 0.20 or overall < 0.20:
            return (
                "collapsed SCRUB artifact detected "
                f"(retained_accuracy={retained:.4f}, overall_accuracy={overall:.4f})"
            )
    except Exception as exc:
        return f"unreadable SCRUB utility file: {exc!r}"
    return None

def archive_invalid_method_artifacts(
    run_dir: Path,
    method: str,
) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = run_dir / "invalidated_v7" / f"{method}_{timestamp}"
    archive_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        method_model_path(run_dir, method),
        run_dir / "metrics" / f"{method}_utility.csv",
        run_dir / "metrics" / f"{method}_mia.csv",
        run_dir / "metrics" / f"{method}_runtime.csv",
        run_dir / "metrics" / f"{method}_per_class.csv",
        run_dir / "metrics" / f"{method}_metadata.json",
        run_dir / "features" / f"{method}.npz",
        run_dir / "features" / f"{method}_probs.npz",
    ]
    for source in candidates:
        if source.exists() and method != "original":
            shutil.move(str(source), str(archive_dir / source.name))

    stage_dir = method_stage_dir(run_dir, method)
    if stage_dir.exists():
        shutil.move(str(stage_dir), str(archive_dir / stage_dir.name))
    return archive_dir

def v6_resume_report(
    cfg: ExperimentConfig,
    seed: int,
) -> pd.DataFrame:
    run_dir = seed_dir(cfg, seed)
    rows: List[Dict[str, object]] = []
    for method in cfg.enabled_methods:
        model_path = method_model_path(run_dir, method)
        utility_path = method_metric_path(run_dir, method, "utility")
        mia_path = method_metric_path(run_dir, method, "mia")
        runtime_path = method_metric_path(run_dir, method, "runtime")
        class_path = method_metric_path(run_dir, method, "per_class")
        issue = method_artifact_quality_issue(method, utility_path)
        complete = all(
            path.exists()
            for path in (model_path, utility_path, mia_path, runtime_path, class_path)
        ) and issue is None
        if complete:
            state = "complete"
        elif model_path.exists() and issue is None:
            state = "model_saved_evaluation_pending"
        elif issue is not None:
            state = "invalid_will_be_rebuilt"
        elif method_stage_dir(run_dir, method).exists():
            state = "checkpoint_or_partial_stage"
        else:
            state = "not_started"
        rows.append({
            "seed": seed,
            "method": method,
            "state": state,
            "model": model_path.exists(),
            "utility": utility_path.exists(),
            "mia": mia_path.exists(),
            "runtime": runtime_path.exists(),
            "per_class": class_path.exists(),
            "issue": issue or "",
        })
    frame = pd.DataFrame(rows)
    display(frame)
    return frame

def run_one_method(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    method: str,
    force: bool = False,
) -> Dict[str, Path]:

    if method not in set(cfg.enabled_methods) | {"head_reset"}:
        raise ValueError(f"Method is not configured: {method}")

    run_dir = seed_dir(cfg, seed)
    proxy_path = run_dir / "proxies" / "proxies.npz"
    if not proxy_path.exists():
        raise FileNotFoundError(
            f"Seed {seed} is not prepared. Run its Stage 3 cell first."
        )

    model_path = method_model_path(run_dir, method)
    utility_path = method_metric_path(run_dir, method, "utility")
    mia_path = method_metric_path(run_dir, method, "mia")
    runtime_path = method_metric_path(run_dir, method, "runtime")
    class_path = method_metric_path(run_dir, method, "per_class")
    metadata_path = run_dir / "metrics" / f"{method}_metadata.json"

    quality_issue = method_artifact_quality_issue(method, utility_path)
    if quality_issue is not None and not force:
        archive_dir = archive_invalid_method_artifacts(run_dir, method)
        print(f"[{method}][seed={seed}] {quality_issue}")
        print("Archived invalid artifacts to:", archive_dir)

    complete = all(
        path.exists()
        for path in (model_path, utility_path, mia_path, runtime_path, class_path)
    )
    if complete and not force:
        print(f"[{method}][seed={seed}] complete; skipping.")
        return {
            "model": model_path,
            "utility": utility_path,
            "mia": mia_path,
            "runtime": runtime_path,
            "per_class": class_path,
        }

    if force and method != "original":
        for path in (
            model_path,
            utility_path,
            mia_path,
            runtime_path,
            class_path,
            metadata_path,
        ):
            path.unlink(missing_ok=True)
        shutil.rmtree(method_stage_dir(run_dir, method), ignore_errors=True)

    reset_tensorflow(seed)
    bundle = load_dataset(cfg)
    forget_classes = cfg.forget_classes_by_dataset[cfg.dataset]
    split = make_unlearning_split(
        bundle,
        forget_classes,
        cfg.retrain_validation_fraction,
        seed,
    )
    original_metadata = load_original_metadata(cfg)
    output_is_logits = bool(original_metadata["output_is_logits"])
    original_path = method_model_path(run_dir, "original")

    proxies = np.empty((0,) + bundle.input_shape, dtype=np.float32)
    proxy_labels = np.empty((0,), dtype=np.int64)
    if method in {"scrubref_head", "scrubref_rep"}:
        with np.load(proxy_path) as cached:
            proxies = cached["images"].astype(np.float32, copy=True)
            proxy_labels = cached["labels"].astype(np.int64, copy=True)

    ctx.active_method_name = method
    ctx.active_method_dir = method_stage_dir(run_dir, method)
    ctx.active_fit_counter = 0
    ctx.active_method_dir.mkdir(parents=True, exist_ok=True)
    resume_artifacts_before = any(ctx.active_method_dir.rglob("*"))
    set_stage_status(
        cfg,
        seed,
        method,
        "running",
        resumed=resume_artifacts_before,
    )
    started = time.perf_counter()

    try:
        metadata: Dict[str, float] = {}
        reused_saved_model = float(model_path.exists() and not force)
        training_seconds = float("nan")
        training_peak_gpu_mb = 0.0

        if method == "original":
            if not model_path.exists():
                raise FileNotFoundError(f"Original model is missing: {model_path}")
            training_seconds = 0.0
            reused_saved_model = 1.0
        elif not model_path.exists() or force:
            original = load_saved_model(original_path)
            model, metadata = build_method(
                method,
                original,
                split,
                bundle,
                proxies,
                proxy_labels,
                forget_classes,
                output_is_logits,
                cfg,
                ctx,
                seed,
            )
            training_seconds = time.perf_counter() - started
            training_peak_gpu_mb = peak_gpu_memory_mb()
            if cfg.save_models:
                temporary_model = model_path.with_name(
                    model_path.stem + "_writing.keras"
                )
                temporary_model.unlink(missing_ok=True)
                model.save(temporary_model)
                temporary_model.replace(model_path)
            del model, original
            release_memory(clear_session=True)
        else:
            print(
                f"[{method}][seed={seed}] saved model found; "
                "skipping training and completing evaluation."
            )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Method model was not saved successfully: {model_path}"
            )

        reset_tensorflow(seed)
        ctx.active_method_name = method
        model = load_saved_model(model_path)
        utility, class_accuracy = evaluate_utility(
            model,
            bundle,
            cfg,
            ctx,
            forget_classes,
            output_is_logits,
            cfg.eval_batch_size,
            seed,
        )
        mia = evaluate_membership_inference(
            model,
            split,
            bundle,
            cfg,
            ctx,
            output_is_logits,
            cfg.eval_batch_size,
            cfg.mia_attack_repeats,
            seed,
        )
        evaluation_peak_gpu_mb = peak_gpu_memory_mb()
        changed_weights = [
            np.asarray(weight).copy()
            for weight in model.get_weights()
        ]
        del model
        release_memory(clear_session=True)

        if method == "original":
            parameter_stats = {
                "changed_parameter_fraction": 0.0,
                "relative_l2_parameter_change": 0.0,
            }
        else:
            original_for_weights = load_saved_model(original_path)
            original_weights = [
                np.asarray(weight).copy()
                for weight in original_for_weights.get_weights()
            ]
            del original_for_weights
            release_memory(clear_session=True)
            parameter_stats = parameter_change_statistics_from_weights(
                original_weights,
                changed_weights,
            )
            del original_weights
        del changed_weights
        release_memory(clear_session=True)

        runtime_row = {
            "seed": seed,
            "method": method,
            "runtime_seconds": training_seconds,
            "peak_gpu_memory_mb": max(
                float(training_peak_gpu_mb),
                float(evaluation_peak_gpu_mb),
            ),
            "reused_saved_model": reused_saved_model,
            "resumed_from_checkpoint": float(resume_artifacts_before),
            "runtime_valid_for_comparison": float(
                not resume_artifacts_before and not reused_saved_model
            ),
            "output_is_logits": float(output_is_logits),
            **parameter_stats,
        }
        utility_row = {
            "seed": seed,
            "method": method,
            **utility,
            **metadata,
        }
        mia_row = {"seed": seed, "method": method, **mia}
        class_rows = [
            {
                "seed": seed,
                "method": method,
                "class_id": class_id,
                "class_name": bundle.class_names[class_id],
                "is_forgotten": int(class_id in forget_classes),
                "accuracy": float(accuracy),
            }
            for class_id, accuracy in enumerate(class_accuracy)
        ]

        atomic_write_dataframe(utility_path, pd.DataFrame([utility_row]))
        atomic_write_dataframe(mia_path, pd.DataFrame([mia_row]))
        atomic_write_dataframe(runtime_path, pd.DataFrame([runtime_row]))
        atomic_write_dataframe(class_path, pd.DataFrame(class_rows))
        atomic_write_json(
            metadata_path,
            {
                "method": method,
                "seed": seed,
                "training_seconds": training_seconds,
                "metadata": metadata,
                "completed_at": utc_now(),
                "v7_memory_safe_evaluation": True,
            },
        )
        set_stage_status(
            cfg,
            seed,
            method,
            "complete",
            utility=utility,
            mia=mia,
        )
        print(f"[{method}][seed={seed}] complete")
        print("Utility:", utility)
        print("MIA:", mia)
    except Exception as exc:
        set_stage_status(
            cfg,
            seed,
            method,
            "failed",
            error=repr(exc),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        ctx.active_method_name = None
        ctx.active_method_dir = None
        ctx.active_fit_counter = 0
        release_memory(clear_session=True)

    return {
        "model": model_path,
        "utility": utility_path,
        "mia": mia_path,
        "runtime": runtime_path,
        "per_class": class_path,
    }

def run_method_for_seeds(
    method: str,
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seeds: Optional[Sequence[int]] = None,
    force: bool = False,
) -> None:
    selected = tuple(seeds or cfg.seeds)
    for seed in selected:
        print("\n" + "=" * 90)
        print(f"Method={method}, dataset={cfg.dataset}, seed={seed}")
        print("=" * 90)
        run_one_method(cfg, ctx, seed, method, force=force)

def status_dashboard(
    cfg: ExperimentConfig,
    seeds: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for seed in tuple(seeds or cfg.seeds):
        for stage in ("prepare",) + cfg.enabled_methods:
            path = stage_status_path(cfg, seed, stage)
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                rows.append({
                    "seed": seed,
                    "stage": stage,
                    "state": payload.get("state", "unknown"),
                    "updated_at": payload.get("updated_at", ""),
                    "error": payload.get("error", ""),
                })
            else:
                rows.append({"seed": seed, "stage": stage, "state": "not_started", "updated_at": "", "error": ""})
    frame = pd.DataFrame(rows)
    display(frame)
    return frame
#########################

def migrate_existing_mia_outputs_v7(
    cfg: ExperimentConfig,
    seed: int,
) -> pd.DataFrame:
    """Upgrade existing MIA CSVs without rerunning models."""
    rows: List[Dict[str, object]] = []
    run_dir = seed_dir(cfg, seed)
    for method in cfg.core_methods:
        path = method_metric_path(run_dir, method, "mia")
        if not path.exists():
            rows.append({"seed": seed, "method": method, "state": "missing"})
            continue
        frame = pd.read_csv(path)
        if frame.empty or "mia_learned_auc" not in frame.columns:
            rows.append({"seed": seed, "method": method, "state": "invalid"})
            continue
        if "mia_learned_auc_raw" not in frame.columns:
            frame["mia_learned_auc_raw"] = frame["mia_learned_auc"].astype(float)
        raw = frame["mia_learned_auc_raw"].astype(float)
        frame["mia_learned_auc"] = np.maximum(raw, 1.0 - raw)
        frame["mia_schema_version"] = V7_AUDIT_VERSION
        atomic_write_dataframe(path, frame)
        rows.append({
            "seed": seed,
            "method": method,
            "state": "upgraded",
            "raw_auc": float(frame.iloc[0]["mia_learned_auc_raw"]),
            "corrected_auc": float(frame.iloc[0]["mia_learned_auc"]),
        })
    report = pd.DataFrame(rows)
    display(report)
    return report

def refresh_method_evaluation_v7(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    method: str,
    continuation_seconds: float = float("nan"),
) -> Dict[str, Path]:
    """Recompute utility, MIA, and per-class metrics from a saved model only."""
    run_dir = seed_dir(cfg, seed)
    model_path = method_model_path(run_dir, method)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model is missing: {model_path}")

    reset_tensorflow(seed)
    bundle = load_dataset(cfg)
    forget_classes = cfg.forget_classes_by_dataset[cfg.dataset]
    split = make_unlearning_split(
        bundle,
        forget_classes,
        cfg.retrain_validation_fraction,
        seed,
    )
    output_is_logits = bool(load_original_metadata(cfg)["output_is_logits"])
    model = load_saved_model(model_path)
    try:
        utility, class_accuracy = evaluate_utility(
            model,
            bundle,
            cfg,
            ctx,
            forget_classes,
            output_is_logits,
            cfg.eval_batch_size,
            seed,
        )
        mia = evaluate_membership_inference(
            model,
            split,
            bundle,
            cfg,
            ctx,
            output_is_logits,
            cfg.eval_batch_size,
            cfg.mia_attack_repeats,
            seed,
        )
    finally:
        del model
        release_memory(clear_session=True)

    utility_path = method_metric_path(run_dir, method, "utility")
    mia_path = method_metric_path(run_dir, method, "mia")
    class_path = method_metric_path(run_dir, method, "per_class")
    runtime_path = method_metric_path(run_dir, method, "runtime")

    atomic_write_dataframe(
        utility_path,
        pd.DataFrame([{"seed": seed, "method": method, **utility}]),
    )
    atomic_write_dataframe(
        mia_path,
        pd.DataFrame([{"seed": seed, "method": method, **mia, "mia_schema_version": V7_AUDIT_VERSION}]),
    )
    atomic_write_dataframe(
        class_path,
        pd.DataFrame([
            {
                "seed": seed,
                "method": method,
                "class_id": class_id,
                "class_name": bundle.class_names[class_id],
                "is_forgotten": int(class_id in forget_classes),
                "accuracy": float(accuracy),
            }
            for class_id, accuracy in enumerate(class_accuracy)
        ]),
    )

    if runtime_path.exists():
        runtime = pd.read_csv(runtime_path)
    else:
        runtime = pd.DataFrame([{"seed": seed, "method": method}])
    runtime["v7_continuation_seconds"] = continuation_seconds
    runtime["runtime_valid_for_comparison"] = 0.0
    runtime["runtime_note"] = "seed upgraded from saved checkpoint; utility/privacy valid, full wall-clock excluded"
    atomic_write_dataframe(runtime_path, runtime)

    set_stage_status(
        cfg,
        seed,
        method,
        "complete",
        utility=utility,
        mia=mia,
        v7_refreshed=True,
    )
    print(f"[{method}][seed={seed}] v7 evaluation refreshed")
    print("Utility:", utility)
    print("MIA:", mia)
    return {
        "model": model_path,
        "utility": utility_path,
        "mia": mia_path,
        "runtime": runtime_path,
        "per_class": class_path,
    }

def continue_retrained_reference_v7(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    ) -> Dict[str, Path]:
    """Continue an existing 35-epoch retraining model for the shared v7 phase two."""
    global ACTIVE_METHOD_DIR, ACTIVE_FIT_COUNTER, ACTIVE_METHOD_NAME

    run_dir = seed_dir(cfg, seed)
    model_path = method_model_path(run_dir, "retrained")
    if not model_path.exists():
        raise FileNotFoundError(
            "The phase-one retrained model is missing. Run the retrained Stage 4 cell instead."
        )

    phase_dir = run_dir / "stages" / "retrained_v7_phase2"
    marker = phase_dir / "complete.json"
    continuation_seconds = float("nan")

    if not marker.exists():
        reset_tensorflow(seed)
        bundle = load_dataset(cfg)
        split = make_unlearning_split(
            bundle,
            cfg.forget_classes_by_dataset[cfg.dataset],
            cfg.retrain_validation_fraction,
            seed,
        )
        output_is_logits = bool(load_original_metadata(cfg)["output_is_logits"])
        model = load_saved_model(model_path)

        ACTIVE_METHOD_NAME = "retrained_v7_phase2"
        ACTIVE_METHOD_DIR = phase_dir
        ACTIVE_FIT_COUNTER = 0
        phase_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        set_stage_status(cfg, seed, "retrained_v7_phase2", "running")
        try:
            model = train_supervised(
                model,
                split.retain_train_items,
                split.retain_train_labels,
                cfg,
                bundle,
                output_is_logits,
                V7_RETRAIN_EXTRA_EPOCHS,
                cfg.batch_size,
                V7_RETRAIN_PHASE2_LR,
                ctx,
                seed + 1000,
                validation=(split.retain_val_items, split.retain_val_labels),
                train_all=True,
            )
            continuation_seconds = time.perf_counter() - started
            temporary = model_path.with_name(model_path.stem + "_v7_writing.keras")
            temporary.unlink(missing_ok=True)
            model.save(temporary)
            temporary.replace(model_path)
            atomic_write_json(marker, {
                "seed": seed,
                "extra_epochs": V7_RETRAIN_EXTRA_EPOCHS,
                "learning_rate": V7_RETRAIN_PHASE2_LR,
                "continuation_seconds": continuation_seconds,
                "completed_at": utc_now(),
            })
            set_stage_status(
                cfg,
                seed,
                "retrained_v7_phase2",
                "complete",
                continuation_seconds=continuation_seconds,
            )
        except Exception as exc:
            set_stage_status(
                cfg,
                seed,
                "retrained_v7_phase2",
                "failed",
                error=repr(exc),
                traceback=traceback.format_exc(),
            )
            raise
        finally:
            del model
            ctx.active_method_dir = None
            ctx.active_method_name = None
            ctx.active_fit_counter = 0
            release_memory(clear_session=True)
    else:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        continuation_seconds = float(payload.get("continuation_seconds", float("nan")))
        print(f"[retrained][seed={seed}] v7 phase two already complete; skipping training.")

    for stale in (
        run_dir / "features" / "retrained.npz",
        run_dir / "features" / "retrained_probs.npz",
        run_dir / "representation_metrics.csv",
    ):
        stale.unlink(missing_ok=True)

    return refresh_method_evaluation_v7(
        cfg,
        ctx,
        seed,
        "retrained",
        continuation_seconds=continuation_seconds,
    )

def upgrade_seed_to_v7(
    cfg: ExperimentConfig,
    ctx: TrainingContext,
    seed: int,
    continue_existing_retrained: bool = False,
) -> None:
    print(f"Applying v7 migration to seed {seed}")
    migrate_existing_mia_outputs_v7(cfg, seed)
    if continue_existing_retrained:
        continue_retrained_reference_v7(cfg, ctx, seed)
    else:
        print("No existing retraining continuation requested for this seed.")
    print("v7 seed upgrade complete.")

# =============================================================================
# Representation Audit Pipeline
# =============================================================================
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