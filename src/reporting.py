from pathlib import Path
from IPython.display import display

import zipfile

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


from src.config import ExperimentConfig
from src.utils import (
    seed_dir,
    experiment_dir,
    method_metric_path,
    method_model_path,
    atomic_write_dataframe,
    atomic_write_json,
    utc_now
)

METHOD_ROLE = {
    "original": "Untouched reference",
    "retrained": "Retain-only retraining reference",
    "logit_clamp": "Output-only control",
    "retain_finetune": "Retained-data fine-tuning control",
    "scrubref_head": "Proposed method: head-only",
    "scrubref_rep": "Proposed method: representation-aware",
    "unsir": "UNSIR baseline",
    "bad_teacher": "Bad Teacher baseline",
    "scrub": "SCRUB baseline",
    "ssd": "SSD baseline",
}


# =============================================================================
# File and row reading utilities
# =============================================================================
def _read_single_row(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path)
    if frame.empty:
        raise RuntimeError(f"Empty result file: {path}")
    return frame.iloc[0].to_dict()

# =============================================================================
# Publication archiving and packaging
# =============================================================================
def create_publication_zip(
    cfg: ExperimentConfig,
    aggregate_dir: Path,
    seed: int = 42,
    version: str = "v8",
) -> Path:
    """
    Creates a lightweight publication ZIP archive excluding heavy model (.keras)
    and feature (.npz) files.
    """
    run_dir = seed_dir(cfg, seed)
    zip_path = Path(cfg.results_root) / f"{cfg.dataset}_seed{seed}_fast_publication_package_{version}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        # Final tables, figures, manifest, and professor handoff
        if aggregate_dir.exists():
            for path in aggregate_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, Path(f"aggregate_seed{seed}") / path.relative_to(aggregate_dir))

        # Lightweight per-method evidence
        for folder_name in ("metrics", "status", "stages", "proxies"):
            folder = run_dir / folder_name
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".csv", ".json", ".txt", ".log"}:
                    archive.write(path, Path(f"seed_{seed}/{folder_name}") / path.relative_to(folder))

        # Essential metadata files
        for path in (run_dir / "config.json", run_dir / "representation_metrics.csv"):
            if path.exists():
                archive.write(path, Path(f"seed_{seed}") / path.name)

    print(f"Final publication ZIP created: {zip_path}")
    print("This package excludes large .keras and .npz files.")
    return zip_path

def build_single_seed_publication_package(
    cfg: ExperimentConfig,
    seed: int = 42,
) -> dict:
    METHOD_ORDER = list(cfg.enabled_methods)
    run_dir = seed_dir(cfg, seed)
    aggregate_dir = experiment_dir(cfg) / "aggregate_seed42"
    figure_dir = aggregate_dir / "figures"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    representation_path = run_dir / "representation_metrics.csv"
    if not representation_path.exists():
        raise FileNotFoundError(
            f"Missing {representation_path}. Finish Stage 6 before Stage 7."
        )
    representation = pd.read_csv(representation_path)
    if representation.empty:
        raise RuntimeError("representation_metrics.csv is empty")
    representation = representation.set_index("method", drop=False)

    rows = []
    completeness_rows = []
    for method in METHOD_ORDER:
        utility_path = method_metric_path(run_dir, method, "utility")
        mia_path = method_metric_path(run_dir, method, "mia")
        runtime_path = method_metric_path(run_dir, method, "runtime")
        per_class_path = method_metric_path(run_dir, method, "per_class")
        model_path = method_model_path(run_dir, method)

        complete = all(
            path.exists()
            for path in (utility_path, mia_path, runtime_path, per_class_path, model_path)
        ) and method in representation.index
        completeness_rows.append({
            "seed": seed,
            "method": method,
            "model": model_path.exists(),
            "utility": utility_path.exists(),
            "mia": mia_path.exists(),
            "runtime": runtime_path.exists(),
            "per_class": per_class_path.exists(),
            "representation": method in representation.index,
            "complete": complete,
        })
        if not complete:
            continue

        utility = _read_single_row(utility_path)
        mia = _read_single_row(mia_path)
        runtime = _read_single_row(runtime_path)
        rep = representation.loc[method].to_dict()

        row = {
            "seed": seed,
            "method": method,
            "method_role": METHOD_ROLE.get(method, method),
            "is_scrubref": method.startswith("scrubref"),
        }
        for source in (utility, mia, runtime, rep):
            for key, value in source.items():
                if key not in {"seed", "method"}:
                    row[key] = value
        rows.append(row)

    completeness = pd.DataFrame(completeness_rows)
    atomic_write_dataframe(aggregate_dir / "publication_completeness.csv", completeness)
    incomplete = completeness[~completeness["complete"]]
    if not incomplete.empty:
        display(incomplete)
        raise RuntimeError("Incomplete method artifacts remain. Run the missing stages first.")

    summary = pd.DataFrame(rows)
    order_map = {method: index for index, method in enumerate(METHOD_ORDER)}
    summary["method_order"] = summary["method"].map(order_map)
    summary = summary.sort_values("method_order").drop(columns="method_order").reset_index(drop=True)

    original_retained = float(summary.loc[summary["method"] == "original", "retained_accuracy"].iloc[0])
    retrained_retained = float(summary.loc[summary["method"] == "retrained", "retained_accuracy"].iloc[0])
    retrained_probe_forget = float(summary.loc[summary["method"] == "retrained", "linear_probe_forgotten_accuracy"].iloc[0])
    summary["retained_drop_vs_original_pp"] = 100.0 * (original_retained - summary["retained_accuracy"])
    summary["retained_gap_vs_retrained_pp"] = 100.0 * (summary["retained_accuracy"] - retrained_retained)
    summary["forgotten_accuracy_pct"] = 100.0 * summary["forgotten_accuracy"]
    summary["retained_accuracy_pct"] = 100.0 * summary["retained_accuracy"]
    summary["learned_mia_excess_over_random"] = summary["mia_learned_auc"] - 0.5
    summary["output_forgetting_pass"] = summary["forgotten_accuracy"] <= 0.05
    summary["empirical_mia_pass"] = summary["mia_learned_auc"] <= 0.60
    summary["utility_vs_retrained_pass"] = summary["retained_gap_vs_retrained_pp"].abs() <= 3.0
    summary["representation_changed"] = summary["cka_to_original"] < 0.95
    summary["closer_to_retrained_than_original"] = summary["cka_to_retrained"] > summary["cka_to_original"]
    summary["probe_gap_vs_retrained_pp"] = 100.0 * (summary["linear_probe_forgotten_accuracy"] - retrained_probe_forget)
    summary["probe_reference_pass"] = summary["probe_gap_vs_retrained_pp"].abs() <= 10.0
    summary["representation_reference_pass"] = (
        summary["representation_changed"]
        & (summary["closer_to_retrained_than_original"] | summary["probe_reference_pass"])
    )
    summary["runtime_reportable"] = summary.get(
        "runtime_valid_for_comparison",
        pd.Series(False, index=summary.index),
    ).fillna(0).astype(bool)

    atomic_write_dataframe(aggregate_dir / "single_seed_method_summary.csv", summary)

    main_columns = [
        "method",
        "method_role",
        "retained_accuracy_pct",
        "forgotten_accuracy_pct",
        "mia_learned_auc",
        "nll",
        "ece_15",
        "cka_to_original",
        "cka_to_retrained",
        "linear_probe_forgotten_accuracy",
        "runtime_seconds",
        "runtime_reportable",
    ]
    main_table = summary[main_columns].copy()
    atomic_write_dataframe(aggregate_dir / "paper_table_main.csv", main_table)

    representation_columns = [
        "method",
        "cka_to_original",
        "cka_to_retrained",
        "linear_probe_overall_accuracy",
        "linear_probe_forgotten_accuracy",
        "linear_probe_retained_accuracy",
        "knn_overall_accuracy",
        "knn_forgotten_accuracy",
        "knn_retained_accuracy",
        "js_to_retrained_all",
        "js_to_retrained_retain",
        "js_to_retrained_forget",
        "prediction_disagreement_to_retrained",
        "probe_test_forgotten_count",
    ]
    atomic_write_dataframe(
        aggregate_dir / "paper_table_representation.csv",
        summary[representation_columns],
    )

    runtime_table = summary[[
        "method",
        "runtime_seconds",
        "runtime_valid_for_comparison",
        "reused_saved_model",
        "resumed_from_checkpoint",
        "peak_gpu_memory_mb",
        "changed_parameter_fraction",
        "relative_l2_parameter_change",
    ]].copy()
    atomic_write_dataframe(aggregate_dir / "paper_table_runtime.csv", runtime_table)

    design_methods = [
        "original",
        "retrained",
        "logit_clamp",
        "retain_finetune",
        "scrubref_head",
        "scrubref_rep",
    ]
    design_comparison = summary[summary["method"].isin(design_methods)][[
        "method",
        "method_role",
        "retained_accuracy_pct",
        "forgotten_accuracy_pct",
        "mia_learned_auc",
        "cka_to_original",
        "cka_to_retrained",
        "linear_probe_forgotten_accuracy",
        "retained_gap_vs_retrained_pp",
    ]].copy()
    atomic_write_dataframe(
        aggregate_dir / "scrubref_design_comparison.csv",
        design_comparison,
    )

    readiness = summary[summary["method"].isin(["scrubref_head", "scrubref_rep"])][[
        "method",
        "retained_drop_vs_original_pp",
        "retained_gap_vs_retrained_pp",
        "forgotten_accuracy_pct",
        "mia_learned_auc",
        "cka_to_original",
        "cka_to_retrained",
        "linear_probe_forgotten_accuracy",
        "probe_gap_vs_retrained_pp",
        "closer_to_retrained_than_original",
        "output_forgetting_pass",
        "empirical_mia_pass",
        "utility_vs_retrained_pass",
        "representation_changed",
        "probe_reference_pass",
        "representation_reference_pass",
    ]].copy()
    readiness["all_primary_checks_pass"] = readiness[[
        "output_forgetting_pass",
        "empirical_mia_pass",
        "utility_vs_retrained_pass",
        "representation_reference_pass",
    ]].all(axis=1)
    atomic_write_dataframe(aggregate_dir / "reviewer_readiness_checks.csv", readiness)

    evidence = pd.DataFrame([
        {
            "reviewer_concern": "Full retraining reference",
            "evidence": "retrained utility, MIA, calibration, and representation rows",
            "artifact": "paper_table_main.csv; paper_table_representation.csv",
            "status": "complete",
        },
        {
            "reviewer_concern": "Comparison with established baselines",
            "evidence": "UNSIR, Bad Teacher, SCRUB, and SSD under one evaluation protocol",
            "artifact": "single_seed_method_summary.csv",
            "status": "complete for seed 42",
        },
        {
            "reviewer_concern": "Output suppression is not representation unlearning",
            "evidence": "logit-clamp and head-only CKA versus representation-aware ScrubRef",
            "artifact": "scrubref_design_comparison.csv",
            "status": "complete",
        },
        {
            "reviewer_concern": "Membership-inference evaluation",
            "evidence": "direction-corrected learned attack plus confidence/loss/entropy attacks",
            "artifact": "paper_table_main.csv and per-method *_mia.csv files",
            "status": "complete",
        },
        {
            "reviewer_concern": "Calibration and predictive quality",
            "evidence": "NLL, Brier score, ECE, top-5 accuracy, macro-F1, balanced accuracy",
            "artifact": "paper_table_main.csv and per-method *_utility.csv files",
            "status": "complete",
        },
        {
            "reviewer_concern": "Representation analysis",
            "evidence": "CKA, linear probe, kNN, JS divergence, prediction disagreement",
            "artifact": "paper_table_representation.csv",
            "status": "complete",
        },
        {
            "reviewer_concern": "Statistical stability",
            "evidence": "Fixed seed 42 only",
            "artifact": "config.json",
            "status": "not a multi-seed claim",
        },
    ])
    atomic_write_dataframe(aggregate_dir / "reviewer_evidence_map.csv", evidence)

    # Accuracy figure.
    positions = np.arange(len(summary))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(11, len(summary) * 1.15), 5.8))
    ax.bar(positions - width / 2, summary["retained_accuracy"], width, label="Retained accuracy")
    ax.bar(positions + width / 2, summary["forgotten_accuracy"], width, label="Forgotten accuracy")
    ax.set_xticks(positions, summary["method"], rotation=35, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "seed42_accuracy.png", dpi=240)
    plt.close(fig)

    # Utility/privacy trade-off.
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for _, row in summary.iterrows():
        ax.scatter(row["mia_learned_auc"], row["retained_accuracy"], s=70)
        ax.annotate(row["method"], (row["mia_learned_auc"], row["retained_accuracy"]), xytext=(5, 4), textcoords="offset points")
    ax.axvline(0.5, linestyle="--", linewidth=1.0)
    ax.set_xlim(0.48, max(0.80, float(summary["mia_learned_auc"].max()) + 0.03))
    ax.set_ylim(0.0, 0.9)
    ax.set_xlabel("Direction-corrected learned MIA ROC-AUC (lower is better)")
    ax.set_ylabel("Retained accuracy (higher is better)")
    fig.tight_layout()
    fig.savefig(figure_dir / "seed42_utility_privacy_tradeoff.png", dpi=240)
    plt.close(fig)

    # Representation similarity figure.
    fig, ax = plt.subplots(figsize=(max(11, len(summary) * 1.15), 5.8))
    ax.bar(positions - width / 2, summary["cka_to_original"], width, label="CKA to original")
    ax.bar(positions + width / 2, summary["cka_to_retrained"], width, label="CKA to retrained")
    ax.set_xticks(positions, summary["method"], rotation=35, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Linear CKA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "seed42_representation_cka.png", dpi=240)
    plt.close(fig)

    scrubref_rep = summary.loc[summary["method"] == "scrubref_rep"].iloc[0]
    scrubref_head = summary.loc[summary["method"] == "scrubref_head"].iloc[0]
    retrained = summary.loc[summary["method"] == "retrained"].iloc[0]
    original = summary.loc[summary["method"] == "original"].iloc[0]

    narrative = f"""# ScrubRef single-seed results handoff

Dataset: {cfg.dataset}
Seed: {seed}
Experiment directory: {experiment_dir(cfg)}

## Primary result

The representation-aware ScrubRef variant achieved retained accuracy of {100.0 * scrubref_rep['retained_accuracy']:.2f}%, forgotten accuracy of {100.0 * scrubref_rep['forgotten_accuracy']:.2f}%, and a direction-corrected learned membership-inference ROC-AUC of {scrubref_rep['mia_learned_auc']:.3f}. Its retained accuracy was {100.0 * (scrubref_rep['retained_accuracy'] - retrained['retained_accuracy']):+.2f} percentage points relative to retain-only retraining.

## Representation evidence

ScrubRef-Rep had CKA {scrubref_rep['cka_to_original']:.3f} to the original model and {scrubref_rep['cka_to_retrained']:.3f} to the retrained reference. The forgotten-class linear-probe accuracy was {100.0 * scrubref_rep['linear_probe_forgotten_accuracy']:.2f}%. The output-only logit-clamp and head-only ScrubRef controls should not be described as representation erasure when their CKA to the original model remains near one.

## Important limitations

These are fixed-seed results, not a multi-seed statistical claim. The untouched model retained accuracy was {100.0 * original['retained_accuracy']:.2f}%, while the retain-only retraining reference reached {100.0 * retrained['retained_accuracy']:.2f}%. Runtime comparisons must exclude rows where runtime_valid_for_comparison is false. UNSIR and any other collapsed baseline should be reported transparently as unstable under the evaluated configuration rather than treated as competitive.

## Recommended paper wording

Describe privacy as empirical resistance under the evaluated attacks, not as a formal privacy guarantee. Describe ScrubRef-Rep as changing internal representations and reducing forgotten-class evidence, but do not claim that its representation matches retraining unless the reported CKA and probe results support that statement.
"""
    (aggregate_dir / "professor_handoff.md").write_text(narrative, encoding="utf-8")

    manifest = {
        "dataset": cfg.dataset,
        "seed": seed,
        "experiment_dir": str(experiment_dir(cfg)),
        "single_seed_only": True,
        "methods": METHOD_ORDER,
        "primary_method": "scrubref_rep",
        "generated_at": utc_now(),
        "artifacts": sorted(str(path.relative_to(aggregate_dir)) for path in aggregate_dir.rglob("*") if path.is_file()),
    }
    atomic_write_json(aggregate_dir / "results_manifest.json", manifest)

    print("Single-seed publication package:", aggregate_dir)
    display(main_table)
    display(readiness)
    return {
        "aggregate_dir": aggregate_dir,
        "summary": aggregate_dir / "single_seed_method_summary.csv",
        "main_table": aggregate_dir / "paper_table_main.csv",
        "representation_table": aggregate_dir / "paper_table_representation.csv",
        "readiness": aggregate_dir / "reviewer_readiness_checks.csv",
        "handoff": aggregate_dir / "professor_handoff.md",
    }
