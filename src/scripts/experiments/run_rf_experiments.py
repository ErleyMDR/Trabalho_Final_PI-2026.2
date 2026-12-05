"""
Orquestrador CLI local para treinamento, validação, ajuste de hiperparâmetros,
avaliação final em teste e geração de relatórios dos experimentos Random Forest
(E1–E10) na segmentação de estradas (Massachusetts Roads Dataset).

Exemplos de uso (a partir da raiz `trab_final/`):
    python -m src.scripts.experiments.run_rf_experiments --stage verify
    python -m src.scripts.experiments.run_rf_experiments --stage compare_val --experiments all --resume
    python -m src.scripts.experiments.run_rf_experiments --stage tune_val --resume
    python -m src.scripts.experiments.run_rf_experiments --stage eval_test --experiments all --resume
    python -m src.scripts.experiments.run_rf_experiments --stage report
    python -m src.scripts.experiments.run_rf_experiments --stage all --experiments all --resume
"""

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import pandas as pd

from dataset.dataset import DATASET_FOLDER, load_dataset
from src.model.config import (
    BASELINE_HYPERPARAMETERS,
    BILATERAL_EXPERIMENTS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BILATERAL_DIRNAME,
    DEFAULT_RESULTS_DIR,
    DEFAULT_SAMPLING,
    DEFAULT_THRESHOLD,
    EXPERIMENT_DESCRIPTIONS,
    EXPERIMENT_FEATURE_NAMES,
    EXPERIMENT_ORDER,
    ORIGINAL_EXPERIMENTS,
    THRESHOLD_GRID,
    TUNING_CANDIDATES,
)
from src.model.data_preparation import (
    OUTPUT_FOLDER,
    RF_EXPERIMENTS,
    build_or_load_cached_dataset,
    build_or_load_sampling_manifest,
    resolve_preprocessed_paths,
)
from src.model.evaluation import (
    evaluate_full_split,
    evaluate_sampled_split,
    select_best_threshold,
    verify_dataset_integrity,
)
from src.model.model import RFModelWrapper, create_rf_model, resolve_backend
from src.model.reporting import (
    collect_run_metadata,
    generate_research_summary_markdown,
    merge_and_save_dataframe,
    merge_and_save_json_dict,
    plot_descriptive_uncertainty,
    plot_experiment_comparison,
    plot_feature_importances,
    plot_threshold_curves,
    save_dataframe,
    save_json,
    save_qualitative_panel,
)


def parse_experiments_arg(raw_list: list[str]) -> list[str]:
    if not raw_list or any(item.lower() == "all" for item in raw_list):
        return list(EXPERIMENT_ORDER)
    selected = []
    for item in raw_list:
        for token in item.split(","):
            exp = token.strip().upper()
            if not exp:
                continue
            if exp not in RF_EXPERIMENTS:
                raise ValueError(
                    f"Experimento inválido: '{exp}'. Válidos: {EXPERIMENT_ORDER}"
                )
            if exp not in selected:
                selected.append(exp)
    return selected


def run_verify_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    experiments: list[str],
    output_dir: Path,
) -> dict:
    print("=" * 72)
    print("ETAPA 0 — VERIFICAÇÃO DE INTEGRIDADE DO DATASET E PRÉ-PROCESSAMENTOS")
    print("=" * 72)
    report = verify_dataset_integrity(
        dataset_path,
        preprocessed_paths=preprocessed_paths,
        experiments=experiments,
    )
    save_json(report, output_dir / "integrity_check.json")
    print("Contagem de imagens por partição:", report["split_counts"])
    print("Sobreposição entre partições:   ", report["overlaps"])
    print("Pré-processamentos verificados: ", report["preprocessed_counts"])
    print("Status:", report["status"])
    return report


def run_prepare_cache_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    experiments: list[str],
    cache_dir: Path,
    *,
    n_road: int,
    n_background: int,
    seed: int,
    force_rebuild: bool = False,
) -> None:
    print("=" * 72)
    print("PREPARAÇÃO DE CACHE DOS CONJUNTOS AMOSTRADOS (train e val)")
    print("=" * 72)
    manifests = {
        split: build_or_load_sampling_manifest(
            dataset_path,
            split=split,
            cache_dir=cache_dir,
            n_road=n_road,
            n_background=n_background,
            random_state=seed,
            force_rebuild=force_rebuild,
            verbose=True,
        )
        for split in ("train", "val")
    }
    for exp in experiments:
        for split in ("train", "val"):
            t0 = time.perf_counter()
            X, y, _ = build_or_load_cached_dataset(
                dataset_path,
                experiment=exp,
                split=split,
                cache_dir=cache_dir,
                n_road=n_road,
                n_background=n_background,
                random_state=seed,
                preprocessed_paths=preprocessed_paths,
                sampling_manifest=manifests[split],
                force_rebuild=force_rebuild,
                verbose=False,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"  [{exp}/{split:<5}] X={X.shape} | road={int((y == 1).sum())} "
                f"| bg={int((y == 0).sum())} | {elapsed:.2f}s"
            )
            del X, y
            gc.collect()


def run_compare_val_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    experiments: list[str],
    output_dir: Path,
    cache_dir: Path,
    *,
    backend: str,
    n_road: int,
    n_background: int,
    seed: int,
    batch_size: int,
    resume: bool,
    max_val_images: int | None = None,
    n_qualitative: int = 2,
    perm_repeats: int = 5,
    base_hyperparams: dict | None = None,
) -> pd.DataFrame:
    print("=" * 72)
    print("ETAPA 1 — COMPARAÇÃO CONTROLADA E1–E10 (TREINO EM train, AVALIAÇÃO EM val)")
    print("=" * 72)

    resolved_backend = resolve_backend(backend)
    hp = dict(BASELINE_HYPERPARAMETERS)
    if base_hyperparams:
        hp.update(base_hyperparams)
    hp["random_state"] = seed

    summary_rows: list[dict] = []
    val_dir = output_dir / "val_results"
    models_dir = output_dir / "models"
    curves_dir = output_dir / "threshold_curves"
    per_img_dir = output_dir / "per_image"
    imp_dir = output_dir / "feature_importances"
    qual_dir = output_dir / "figures" / "qualitative_val"

    # Manifesto único compartilhado por todos os experimentos E1–E10
    train_manifest = build_or_load_sampling_manifest(
        dataset_path,
        split="train",
        cache_dir=cache_dir,
        n_road=n_road,
        n_background=n_background,
        random_state=seed,
        verbose=True,
    )
    val_sampled_manifest = build_or_load_sampling_manifest(
        dataset_path,
        split="val",
        cache_dir=cache_dir,
        n_road=n_road,
        n_background=n_background,
        random_state=seed,
        verbose=True,
    )

    for exp in experiments:
        exp_json = val_dir / f"{exp}_summary.json"
        model_file = models_dir / f"{exp}_rf.joblib"

        if resume and exp_json.exists() and model_file.exists():
            print(f"\n[RESUME] {exp} já concluído em val. Carregando {exp_json}.")
            with open(exp_json, "r", encoding="utf-8") as f:
                summary_rows.append(json.load(f))
            continue

        print("\n" + "-" * 72)
        print(f"EXPERIMENTO {exp} — {EXPERIMENT_DESCRIPTIONS[exp]} (backend={resolved_backend})")
        print("-" * 72)

        t_prep0 = time.perf_counter()
        X_train, y_train, _ = build_or_load_cached_dataset(
            dataset_path,
            experiment=exp,
            split="train",
            cache_dir=cache_dir,
            n_road=n_road,
            n_background=n_background,
            random_state=seed,
            preprocessed_paths=preprocessed_paths,
            sampling_manifest=train_manifest,
            verbose=False,
        )
        prep_time_s = time.perf_counter() - t_prep0

        X_val_sampled, y_val_sampled, _ = build_or_load_cached_dataset(
            dataset_path,
            experiment=exp,
            split="val",
            cache_dir=cache_dir,
            n_road=n_road,
            n_background=n_background,
            random_state=seed,
            preprocessed_paths=preprocessed_paths,
            sampling_manifest=val_sampled_manifest,
            verbose=False,
        )

        feature_names = EXPERIMENT_FEATURE_NAMES[exp]
        print(
            f"  Treino amostrado: X={X_train.shape} | "
            f"road={int((y_train == 1).sum())} | bg={int((y_train == 0).sum())} "
            f"| prep={prep_time_s:.2f}s"
        )

        model = create_rf_model(hp, backend=resolved_backend)
        model.fit(X_train, y_train, feature_names=feature_names)
        model_size_mb = model.save(model_file)
        print(
            f"  Treino concluído em {model.train_stats['train_time_s']:.2f}s "
            f"| Modelo salvo: {model_size_mb:.2f} MB"
        )

        # Avaliação diagnóstica no conjunto amostrado (contraste metodológico)
        sampled_val_metrics = evaluate_sampled_split(
            model, X_val_sampled, y_val_sampled, threshold=DEFAULT_THRESHOLD
        )

        # Avaliação completa por imagem em `val` com varredura de limiares em 1 passada
        qual_indices = tuple(range(n_qualitative))
        full_val = evaluate_full_split(
            model,
            dataset_path,
            experiment=exp,
            split="val",
            thresholds=THRESHOLD_GRID,
            batch_size=batch_size,
            preprocessed_paths=preprocessed_paths,
            max_images=max_val_images,
            qualitative_indices=qual_indices,
            verbose=True,
        )

        sel = select_best_threshold(
            full_val["threshold_summary"],
            metric="f1",
            default_threshold=DEFAULT_THRESHOLD,
        )
        best_t = sel["best_threshold"]
        best_m = sel["best_metrics"]
        def_m = sel["default_metrics"]

        print(
            f"  [VAL COMPLETO] t=0.50 -> F1={def_m['f1']:.4f}, IoU={def_m['iou']:.4f} | "
            f"Melhor t={best_t:.2f} -> F1={best_m['f1']:.4f}, IoU={best_m['iou']:.4f}, "
            f"P={best_m['precision']:.4f}, R={best_m['recall']:.4f}, "
            f"Road%={best_m['pred_road_ratio']*100:.2f}% (GT {best_m['gt_road_ratio']*100:.2f}%)"
        )

        # Importância das características (MDI + Permutation Importance)
        imp_rows = model.compute_feature_importances(
            feature_names=feature_names,
            X_val=X_val_sampled,
            y_val=y_val_sampled,
            threshold=best_t,
            n_repeats=perm_repeats,
            random_state=seed,
        )
        save_dataframe(pd.DataFrame(imp_rows), imp_dir / f"{exp}.csv")

        # Salvar curvas de limiar e métricas por imagem
        save_dataframe(
            pd.DataFrame(full_val["threshold_summary"]),
            curves_dir / f"{exp}_val.csv",
        )
        save_dataframe(
            pd.DataFrame(full_val["per_image_by_threshold"][best_t]),
            per_img_dir / f"{exp}_val_best.csv",
        )
        save_dataframe(
            pd.DataFrame(full_val["per_image_descriptive"]),
            per_img_dir / f"{exp}_val_descriptive.csv",
        )
        if DEFAULT_THRESHOLD in full_val["per_image_by_threshold"]:
            save_dataframe(
                pd.DataFrame(full_val["per_image_by_threshold"][DEFAULT_THRESHOLD]),
                per_img_dir / f"{exp}_val_t050.csv",
            )

        # Painéis qualitativos
        for sample in full_val["qualitative_samples"]:
            save_qualitative_panel(
                sample["img_bgr"],
                sample["gt_mask"],
                sample["prob_map"],
                threshold=best_t,
                title=f"{exp} ({EXPERIMENT_DESCRIPTIONS[exp]}) — val/{sample['image_id']}",
                output_path=qual_dir / f"{exp}_{sample['image_id']}.png",
            )

        desc_val = full_val["prob_descriptive_summary"]
        print(
            f"  [VAL DESCRITIVO] H(p)={desc_val['pred_entropy_mean']:.4f} "
            f"(road={desc_val['pred_entropy_road_mean']:.4f}, bg={desc_val['pred_entropy_bg_mean']:.4f}) | "
            f"Skew={desc_val['prob_skewness']:.3f} | Kurt={desc_val['prob_excess_kurtosis']:.3f}"
        )

        summary_row = {
            "experiment": exp,
            "description": EXPERIMENT_DESCRIPTIONS[exp],
            "n_features": len(feature_names),
            "backend": model.backend,
            "threshold": best_t,
            "f1": best_m["f1"],
            "iou": best_m["iou"],
            "precision": best_m["precision"],
            "recall": best_m["recall"],
            "pred_road_ratio": best_m["pred_road_ratio"],
            "gt_road_ratio": best_m["gt_road_ratio"],
            "road_ratio_error": best_m["road_ratio_error"],
            "f1_macro_mean": best_m["f1_macro_mean"],
            "f1_macro_std": best_m["f1_macro_std"],
            "iou_macro_mean": best_m["iou_macro_mean"],
            "iou_macro_std": best_m["iou_macro_std"],
            "precision_macro_mean": best_m["precision_macro_mean"],
            "recall_macro_mean": best_m["recall_macro_mean"],
            **desc_val,
            "t050_f1": def_m["f1"],
            "t050_iou": def_m["iou"],
            "t050_precision": def_m["precision"],
            "t050_recall": def_m["recall"],
            "t050_pred_road_ratio": def_m["pred_road_ratio"],
            "sampled_val_f1_t050": sampled_val_metrics["f1"],
            "sampled_val_iou_t050": sampled_val_metrics["iou"],
            "prep_time_s": float(prep_time_s),
            "train_time_s": model.train_stats["train_time_s"],
            "total_inference_s": full_val["timing"]["total_inference_s"],
            "mean_inference_per_image_s": full_val["timing"]["mean_inference_per_image_s"],
            "peak_ram_mb": full_val["timing"]["peak_ram_mb"],
            "vram_after_mb": model.train_stats["vram_after_mb"],
            "model_size_mb": float(model_size_mb),
            "n_train_samples": model.train_stats["n_samples"],
        }
        save_json(summary_row, exp_json)
        summary_rows.append(summary_row)
        merge_and_save_dataframe(
            pd.DataFrame([summary_row]),
            output_dir / "summary_val.csv",
            key_columns="experiment",
        )

        del X_train, y_train, X_val_sampled, y_val_sampled, model, full_val
        gc.collect()

    summary_df = merge_and_save_dataframe(
        pd.DataFrame(summary_rows),
        output_dir / "summary_val.csv",
        key_columns="experiment",
    )
    print(f"\nResumo de validação salvo em {output_dir / 'summary_val.csv'}")
    return summary_df


def _select_experiments_for_tuning(val_df: pd.DataFrame, top_k_per_group: int = 2) -> list[str]:
    selected: list[str] = []
    for group in (ORIGINAL_EXPERIMENTS, BILATERAL_EXPERIMENTS):
        sub = val_df[val_df["experiment"].isin(group)].sort_values("f1", ascending=False)
        for exp in sub["experiment"].head(top_k_per_group).tolist():
            if exp not in selected:
                selected.append(exp)
    if "E1" in val_df["experiment"].values and "E1" not in selected:
        selected.append("E1")
    return selected


def run_tune_val_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    output_dir: Path,
    cache_dir: Path,
    *,
    tune_experiments: list[str] | None,
    backend: str,
    n_road: int,
    n_background: int,
    seed: int,
    batch_size: int,
    resume: bool,
    max_val_images: int | None = None,
) -> pd.DataFrame:
    print("=" * 72)
    print("ETAPA 2 — OTIMIZAÇÃO DE HIPERPARÂMETROS EXCLUSIVAMENTE EM `val`")
    print("=" * 72)

    val_summary_file = output_dir / "summary_val.csv"
    if tune_experiments:
        target_exps = tune_experiments
    elif val_summary_file.exists():
        val_df = pd.read_csv(val_summary_file)
        target_exps = _select_experiments_for_tuning(val_df, top_k_per_group=2)
    else:
        raise FileNotFoundError(
            f"Execute `--stage compare_val` primeiro ou informe `--tune-experiments` "
            f"(arquivo não encontrado: {val_summary_file})."
        )

    resolved_backend = resolve_backend(backend)
    print(f"Experimentos selecionados para tuning: {target_exps} (backend={resolved_backend})")

    tuning_csv = output_dir / "tuning_val.csv"
    existing_rows: list[dict] = []
    done_keys: set[tuple[str, str]] = set()
    if resume and tuning_csv.exists():
        prev_df = pd.read_csv(tuning_csv)
        existing_rows = prev_df.to_dict(orient="records")
        done_keys = {(r["experiment"], r["config_name"]) for r in existing_rows}

    best_per_exp: dict[str, dict] = {}
    tuned_best_file = output_dir / "tuned_best_configs.json"
    if resume and tuned_best_file.exists():
        with open(tuned_best_file, "r", encoding="utf-8") as f:
            best_per_exp = json.load(f)

    train_manifest = build_or_load_sampling_manifest(
        dataset_path,
        split="train",
        cache_dir=cache_dir,
        n_road=n_road,
        n_background=n_background,
        random_state=seed,
        verbose=True,
    )

    for exp in target_exps:
        X_train, y_train, _ = build_or_load_cached_dataset(
            dataset_path,
            experiment=exp,
            split="train",
            cache_dir=cache_dir,
            n_road=n_road,
            n_background=n_background,
            random_state=seed,
            preprocessed_paths=preprocessed_paths,
            sampling_manifest=train_manifest,
            verbose=False,
        )
        feature_names = EXPERIMENT_FEATURE_NAMES[exp]

        for cand in TUNING_CANDIDATES:
            cfg_name = cand["config_name"]
            if cand.get("cpu_only", False) and resolved_backend == "gpu":
                print(f"  [SKIP GPU] {exp}/{cfg_name} é específico de CPU.")
                continue
            if (exp, cfg_name) in done_keys:
                print(f"  [RESUME] {exp}/{cfg_name} já avaliado.")
                continue

            params = {**BASELINE_HYPERPARAMETERS, **cand, "random_state": seed}
            print(f"\n  [TUNE] {exp} | {cfg_name}")
            model = create_rf_model(params, backend=resolved_backend)
            model.fit(X_train, y_train, feature_names=feature_names)

            full_val = evaluate_full_split(
                model,
                dataset_path,
                experiment=exp,
                split="val",
                thresholds=THRESHOLD_GRID,
                batch_size=batch_size,
                preprocessed_paths=preprocessed_paths,
                max_images=max_val_images,
                verbose=False,
            )
            sel = select_best_threshold(
                full_val["threshold_summary"],
                metric="f1",
                default_threshold=DEFAULT_THRESHOLD,
            )
            best_t = sel["best_threshold"]
            best_m = sel["best_metrics"]

            row = {
                "experiment": exp,
                "config_name": cfg_name,
                "backend": model.backend,
                "n_estimators": params["n_estimators"],
                "max_features": str(params["max_features"]),
                "max_depth": params["max_depth"],
                "min_samples_split": params["min_samples_split"],
                "min_samples_leaf": params["min_samples_leaf"],
                "class_weight": str(params["class_weight"]),
                "threshold": best_t,
                "f1": best_m["f1"],
                "iou": best_m["iou"],
                "precision": best_m["precision"],
                "recall": best_m["recall"],
                "pred_road_ratio": best_m["pred_road_ratio"],
                "f1_macro_mean": best_m["f1_macro_mean"],
                "iou_macro_mean": best_m["iou_macro_mean"],
                "train_time_s": model.train_stats["train_time_s"],
                "mean_inference_per_image_s": full_val["timing"]["mean_inference_per_image_s"],
                "peak_ram_mb": full_val["timing"]["peak_ram_mb"],
            }
            existing_rows.append(row)
            done_keys.add((exp, cfg_name))
            merge_and_save_dataframe(
                pd.DataFrame([row]),
                tuning_csv,
                key_columns=("experiment", "config_name"),
            )

            print(
                f"    -> t={best_t:.2f} | F1={best_m['f1']:.4f} | IoU={best_m['iou']:.4f} | "
                f"P={best_m['precision']:.4f} | R={best_m['recall']:.4f} | "
                f"train={model.train_stats['train_time_s']:.2f}s"
            )

            prev_best = best_per_exp.get(exp)
            if prev_best is None or best_m["f1"] > prev_best["val_f1"]:
                tuned_model_path = output_dir / "models" / f"{exp}_tuned_rf.joblib"
                model_size_mb = model.save(tuned_model_path)
                best_per_exp[exp] = {
                    "experiment": exp,
                    "config_name": cfg_name,
                    "params": {
                        k: v
                        for k, v in params.items()
                        if k not in ("config_name", "cpu_only")
                    },
                    "frozen_threshold": best_t,
                    "val_f1": float(best_m["f1"]),
                    "val_iou": float(best_m["iou"]),
                    "model_path": str(tuned_model_path),
                    "model_size_mb": float(model_size_mb),
                }
                best_per_exp = merge_and_save_json_dict(
                    {exp: best_per_exp[exp]}, tuned_best_file
                )

            del model, full_val
            gc.collect()

        del X_train, y_train
        gc.collect()

    tuning_df = merge_and_save_dataframe(
        pd.DataFrame(existing_rows),
        tuning_csv,
        key_columns=("experiment", "config_name"),
    )
    print(f"\nTuning salvo em {tuning_csv} e melhores configs em {tuned_best_file}")
    return tuning_df


def run_eval_test_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    experiments: list[str],
    output_dir: Path,
    *,
    batch_size: int,
    resume: bool,
    max_test_images: int | None = None,
    n_qualitative: int = 3,
) -> pd.DataFrame:
    print("=" * 72)
    print("ETAPA 3 — AVALIAÇÃO FINAL ÚNICA EM `test` (LIMIAR CONGELADO DE `val`)")
    print("=" * 72)

    val_dir = output_dir / "val_results"
    test_dir = output_dir / "test_results"
    models_dir = output_dir / "models"
    per_img_dir = output_dir / "per_image"
    qual_dir = output_dir / "figures" / "qualitative_test"

    test_rows: list[dict] = []

    for exp in experiments:
        val_json = val_dir / f"{exp}_summary.json"
        model_file = models_dir / f"{exp}_rf.joblib"
        test_json = test_dir / f"{exp}_summary.json"

        if not val_json.exists() or not model_file.exists():
            raise FileNotFoundError(
                f"Artefatos de `val` não encontrados para {exp} ({val_json}, {model_file}). "
                f"Execute `--stage compare_val` primeiro."
            )

        if resume and test_json.exists():
            print(f"\n[RESUME] {exp} já avaliado em test. Carregando {test_json}.")
            with open(test_json, "r", encoding="utf-8") as f:
                test_rows.append(json.load(f))
            continue

        with open(val_json, "r", encoding="utf-8") as f:
            val_info = json.load(f)

        frozen_t = float(val_info["threshold"])
        eval_thresholds = sorted({round(frozen_t, 4), DEFAULT_THRESHOLD})

        print("\n" + "-" * 72)
        print(f"AVALIAÇÃO EM TESTE — {exp} ({EXPERIMENT_DESCRIPTIONS[exp]}) | limiar fixo={frozen_t:.2f}")
        print("-" * 72)

        exp_qual_dir = qual_dir / exp
        exp_qual_dir.mkdir(parents=True, exist_ok=True)

        def _save_test_panel(*, idx: int, image_id: str, img_bgr, gt_mask, prob_map):
            save_qualitative_panel(
                img_bgr,
                gt_mask,
                prob_map,
                threshold=frozen_t,
                title=f"{exp} ({EXPERIMENT_DESCRIPTIONS[exp]}) — test/{image_id}",
                output_path=exp_qual_dir / f"{exp}_{image_id}.png",
            )

        model = RFModelWrapper.load(model_file)
        full_test = evaluate_full_split(
            model,
            dataset_path,
            experiment=exp,
            split="test",
            thresholds=eval_thresholds,
            batch_size=batch_size,
            preprocessed_paths=preprocessed_paths,
            max_images=max_test_images,
            qualitative_indices=(),
            on_image_evaluated=_save_test_panel,
            verbose=True,
        )

        by_t = {round(row["threshold"], 4): row for row in full_test["threshold_summary"]}
        frozen_m = by_t[round(frozen_t, 4)]
        def_m = by_t[DEFAULT_THRESHOLD]

        print(
            f"  [TEST COMPLETO] limiar fixo={frozen_t:.2f} -> "
            f"F1={frozen_m['f1']:.4f} (macro {frozen_m['f1_macro_mean']:.4f}±{frozen_m['f1_macro_std']:.4f}) | "
            f"IoU={frozen_m['iou']:.4f} (macro {frozen_m['iou_macro_mean']:.4f}±{frozen_m['iou_macro_std']:.4f}) | "
            f"P={frozen_m['precision']:.4f} | R={frozen_m['recall']:.4f} | "
            f"Road%={frozen_m['pred_road_ratio']*100:.2f}% (GT {frozen_m['gt_road_ratio']*100:.2f}%)"
        )

        save_dataframe(
            pd.DataFrame(full_test["per_image_by_threshold"][round(frozen_t, 4)]),
            per_img_dir / f"{exp}_test_frozen.csv",
        )
        save_dataframe(
            pd.DataFrame(full_test["per_image_descriptive"]),
            per_img_dir / f"{exp}_test_descriptive.csv",
        )

        desc_test = full_test["prob_descriptive_summary"]
        print(
            f"  [TEST DESCRITIVO] H(p)={desc_test['pred_entropy_mean']:.4f} "
            f"(road={desc_test['pred_entropy_road_mean']:.4f}, bg={desc_test['pred_entropy_bg_mean']:.4f}) | "
            f"Skew={desc_test['prob_skewness']:.3f} | Kurt={desc_test['prob_excess_kurtosis']:.3f}"
        )

        test_row = {
            "experiment": exp,
            "description": EXPERIMENT_DESCRIPTIONS[exp],
            "n_features": len(EXPERIMENT_FEATURE_NAMES[exp]),
            "backend": model.backend,
            "threshold": frozen_t,
            "f1": frozen_m["f1"],
            "iou": frozen_m["iou"],
            "precision": frozen_m["precision"],
            "recall": frozen_m["recall"],
            "pred_road_ratio": frozen_m["pred_road_ratio"],
            "gt_road_ratio": frozen_m["gt_road_ratio"],
            "road_ratio_error": frozen_m["road_ratio_error"],
            "f1_macro_mean": frozen_m["f1_macro_mean"],
            "f1_macro_std": frozen_m["f1_macro_std"],
            "iou_macro_mean": frozen_m["iou_macro_mean"],
            "iou_macro_std": frozen_m["iou_macro_std"],
            "precision_macro_mean": frozen_m["precision_macro_mean"],
            "precision_macro_std": frozen_m["precision_macro_std"],
            "recall_macro_mean": frozen_m["recall_macro_mean"],
            "recall_macro_std": frozen_m["recall_macro_std"],
            **desc_test,
            "t050_f1": def_m["f1"],
            "t050_iou": def_m["iou"],
            "t050_precision": def_m["precision"],
            "t050_recall": def_m["recall"],
            "t050_pred_road_ratio": def_m["pred_road_ratio"],
            "train_time_s": val_info.get("train_time_s"),
            "total_inference_s": full_test["timing"]["total_inference_s"],
            "mean_inference_per_image_s": full_test["timing"]["mean_inference_per_image_s"],
            "peak_ram_mb": full_test["timing"]["peak_ram_mb"],
            "model_size_mb": val_info.get("model_size_mb"),
        }
        save_json(test_row, test_json)
        test_rows.append(test_row)
        merge_and_save_dataframe(
            pd.DataFrame([test_row]),
            output_dir / "summary_test.csv",
            key_columns="experiment",
        )

        del model, full_test
        gc.collect()

    test_df = merge_and_save_dataframe(
        pd.DataFrame(test_rows),
        output_dir / "summary_test.csv",
        key_columns="experiment",
    )

    # Avaliar também modelos otimizados (se existirem)
    tuned_best_file = output_dir / "tuned_best_configs.json"
    if tuned_best_file.exists():
        with open(tuned_best_file, "r", encoding="utf-8") as f:
            tuned_cfgs = json.load(f)

        tuned_test_rows = []
        for exp, cfg in tuned_cfgs.items():
            model_path = Path(cfg["model_path"])
            if not model_path.exists():
                continue
            frozen_t = float(cfg["frozen_threshold"])
            print(
                f"\n  [TESTE MODELO OTIMIZADO] {exp} ({cfg['config_name']}) | t={frozen_t:.2f}"
            )
            exp_tuned_qual_dir = qual_dir / f"{exp}_tuned"
            exp_tuned_qual_dir.mkdir(parents=True, exist_ok=True)

            def _save_tuned_panel(*, idx: int, image_id: str, img_bgr, gt_mask, prob_map, _exp=exp, _cfg=cfg, _t=frozen_t, _dir=exp_tuned_qual_dir):
                save_qualitative_panel(
                    img_bgr,
                    gt_mask,
                    prob_map,
                    threshold=_t,
                    title=f"{_exp} TUNED ({_cfg['config_name']}) — test/{image_id}",
                    output_path=_dir / f"{_exp}_tuned_{image_id}.png",
                )

            model = RFModelWrapper.load(model_path)
            full_test = evaluate_full_split(
                model,
                dataset_path,
                experiment=exp,
                split="test",
                thresholds=(frozen_t, DEFAULT_THRESHOLD),
                batch_size=batch_size,
                preprocessed_paths=preprocessed_paths,
                max_images=max_test_images,
                qualitative_indices=(),
                on_image_evaluated=_save_tuned_panel,
                verbose=False,
            )
            by_t = {round(row["threshold"], 4): row for row in full_test["threshold_summary"]}
            fm = by_t[round(frozen_t, 4)]
            tuned_test_rows.append(
                {
                    "experiment": exp,
                    "config_name": cfg["config_name"],
                    "threshold": frozen_t,
                    "f1": fm["f1"],
                    "iou": fm["iou"],
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "pred_road_ratio": fm["pred_road_ratio"],
                    "gt_road_ratio": fm["gt_road_ratio"],
                    "f1_macro_mean": fm["f1_macro_mean"],
                    "f1_macro_std": fm["f1_macro_std"],
                    "iou_macro_mean": fm["iou_macro_mean"],
                    "iou_macro_std": fm["iou_macro_std"],
                    "mean_inference_per_image_s": full_test["timing"]["mean_inference_per_image_s"],
                }
            )
            del model, full_test
            gc.collect()

        if tuned_test_rows:
            merge_and_save_dataframe(
                pd.DataFrame(tuned_test_rows),
                output_dir / "summary_test_tuned.csv",
                key_columns="experiment",
            )

    print(f"\nResumo de teste salvo em {output_dir / 'summary_test.csv'}")
    return test_df


def run_report_stage(output_dir: Path) -> None:
    print("=" * 72)
    print("ETAPA 4 — GERAÇÃO DE GRÁFICOS E RELATÓRIO CONSOLIDADO")
    print("=" * 72)

    figures_dir = output_dir / "figures"
    val_df = (
        pd.read_csv(output_dir / "summary_val.csv")
        if (output_dir / "summary_val.csv").exists()
        else None
    )
    test_df = (
        pd.read_csv(output_dir / "summary_test.csv")
        if (output_dir / "summary_test.csv").exists()
        else None
    )
    tuning_df = (
        pd.read_csv(output_dir / "tuning_val.csv")
        if (output_dir / "tuning_val.csv").exists()
        else None
    )

    if val_df is not None and not val_df.empty:
        plot_experiment_comparison(val_df, split_label="val", output_dir=figures_dir)
        plot_descriptive_uncertainty(val_df, split_label="val", output_dir=figures_dir)

    if test_df is not None and not test_df.empty:
        plot_experiment_comparison(test_df, split_label="test", output_dir=figures_dir)
        plot_descriptive_uncertainty(test_df, split_label="test", output_dir=figures_dir)

    curves_dir = output_dir / "threshold_curves"
    if curves_dir.is_dir():
        curves = {}
        for csv_path in sorted(curves_dir.glob("*_val.csv")):
            exp = csv_path.stem.replace("_val", "")
            curves[exp] = pd.read_csv(csv_path)
        plot_threshold_curves(curves, output_path=figures_dir / "threshold_curves_val.png")

    imp_dir = output_dir / "feature_importances"
    if imp_dir.is_dir():
        imps = {}
        for csv_path in sorted(imp_dir.glob("*.csv")):
            imps[csv_path.stem] = pd.read_csv(csv_path)
        plot_feature_importances(imps, output_path=figures_dir / "feature_importances.png")

    report_path = generate_research_summary_markdown(
        val_df=val_df,
        test_df=test_df,
        tuning_df=tuning_df,
        output_path=output_dir / "REPORT.md",
    )
    print(f"Relatório Markdown gerado em: {report_path}")
    print(f"Figuras salvas em:            {figures_dir}")


def run_export_colab_stage(
    dataset_path: Path,
    preprocessed_paths: dict[str, Path],
    experiments: list[str],
    cache_dir: Path,
    bundle_dir: Path,
    *,
    n_road: int,
    n_background: int,
    seed: int,
    include_val_test_files: bool = False,
) -> None:
    """
    Gera o pacote leve alternativo (`colab_light_bundle`) para uso no Google Colab
    sem precisar enviar os ~75 GB do split `train` pré-processado:
      - `train_cache/`: arquivos `.npz` com (X_train, y_train, train_ids) de cada experimento
      - `val_cache/`: arquivos `.npz` amostrados de `val` (para Permutation Importance)
      - Opcionalmente (`--include-val-test-files`): copia imagens originais, máscaras,
        `metadata.csv` e arquivos pré-processados apenas de `val` (14 imgs) e `test` (49 imgs).
    """
    print("=" * 72)
    print(f"EXPORTAÇÃO DO PACOTE LEVE PARA COLAB -> {bundle_dir}")
    print("=" * 72)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    run_prepare_cache_stage(
        dataset_path,
        preprocessed_paths,
        experiments,
        cache_dir=bundle_dir / "sampled_cache",
        n_road=n_road,
        n_background=n_background,
        seed=seed,
        force_rebuild=False,
    )

    if include_val_test_files:
        ds_dst = bundle_dir / "massachusetts-roads-dataset"
        ds_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dataset_path / "metadata.csv", ds_dst / "metadata.csv")

        for split in ("val", "test"):
            imgs, lbls = load_dataset(str(dataset_path), split=split)
            for src_str in imgs + lbls:
                src = Path(src_str)
                rel = src.relative_to(dataset_path)
                dst = ds_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(src, dst)

            for _, pre_root in preprocessed_paths.items():
                src_split = pre_root / split
                dst_split = bundle_dir / "output" / pre_root.name / split
                dst_split.mkdir(parents=True, exist_ok=True)
                for f in src_split.glob("*"):
                    if f.is_file():
                        target = dst_split / f.name
                        if not target.exists():
                            shutil.copy2(f, target)

        print("Arquivos de `val` e `test` copiados para o pacote leve.")
    else:
        print(
            "Cache amostrado gerado. Passe `--include-val-test-files` caso queira "
            "copiar também as imagens e pré-processamentos de `val` e `test`."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline local de treinamento, validação e teste do Random Forest (E1–E10)."
    )
    parser.add_argument(
        "--stage",
        choices=[
            "verify",
            "prepare_cache",
            "compare_val",
            "tune_val",
            "eval_test",
            "report",
            "export_colab",
            "all",
        ],
        default="all",
        help="Etapa a executar.",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["all"],
        help="Lista de experimentos (ex.: E1 E2 E6) ou 'all'.",
    )
    parser.add_argument(
        "--tune-experiments",
        nargs="+",
        default=None,
        help="Experimentos específicos para Etapa 2 (padrão: top-2 Original + top-2 Bilateral + E1).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Backend de execução do Random Forest.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(DATASET_FOLDER),
        help="Diretório raiz do dataset original (contendo metadata.csv).",
    )
    parser.add_argument(
        "--output-folder",
        type=Path,
        default=OUTPUT_FOLDER,
        help="Diretório contendo os pré-processamentos (Sobel, LoG0_8, LoG1_0, Bilateral).",
    )
    parser.add_argument(
        "--bilateral-dirname",
        type=str,
        default=DEFAULT_BILATERAL_DIRNAME,
        help="Nome da pasta do filtro bilateral dentro de `--output-folder`.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Diretório onde relatórios, modelos e figuras serão salvos.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Diretório de cache dos conjuntos amostrados `.npz` (padrão: <results-dir>/cache).",
    )
    parser.add_argument("--n-road", type=int, default=DEFAULT_SAMPLING["n_road"])
    parser.add_argument("--n-background", type=int, default=DEFAULT_SAMPLING["n_background"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SAMPLING["random_state"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--n-estimators", type=int, default=BASELINE_HYPERPARAMETERS["n_estimators"])
    parser.add_argument("--max-depth", type=int, default=BASELINE_HYPERPARAMETERS["max_depth"])
    parser.add_argument("--min-samples-leaf", type=int, default=BASELINE_HYPERPARAMETERS["min_samples_leaf"])
    parser.add_argument("--perm-repeats", type=int, default=5)
    parser.add_argument("--max-val-images", type=int, default=None, help="Limite opcional (debug/smoke test).")
    parser.add_argument("--max-test-images", type=int, default=None, help="Limite opcional (debug/smoke test).")
    parser.add_argument("--resume", action="store_true", help="Retoma execução pulando etapas já salvas.")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument(
        "--export-colab-dir",
        type=Path,
        default=None,
        help="Diretório de destino para `--stage export_colab`.",
    )
    parser.add_argument(
        "--include-val-test-files",
        action="store_true",
        help="Inclui imagens e pré-processamentos de val/test no pacote leve do Colab.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    experiments = parse_experiments_arg(args.experiments)
    tune_exps = (
        parse_experiments_arg(args.tune_experiments)
        if args.tune_experiments is not None
        else None
    )

    output_dir: Path = args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir: Path = args.cache_dir if args.cache_dir is not None else (output_dir / "cache")

    preprocessed_paths = resolve_preprocessed_paths(
        args.output_folder,
        bilateral_dirname=args.bilateral_dirname,
    )

    save_json(
        collect_run_metadata(
            {
                "stage": args.stage,
                "experiments": experiments,
                "backend_requested": args.backend,
                "dataset_path": str(args.dataset_path),
                "output_folder": str(args.output_folder),
                "bilateral_dirname": args.bilateral_dirname,
                "sampling": {
                    "n_road": args.n_road,
                    "n_background": args.n_background,
                    "seed": args.seed,
                },
                "batch_size": args.batch_size,
            }
        ),
        output_dir / "run_metadata.json",
    )

    base_hp = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
    }

    if args.stage in ("verify", "all"):
        run_verify_stage(args.dataset_path, preprocessed_paths, experiments, output_dir)

    if args.stage == "prepare_cache":
        run_prepare_cache_stage(
            args.dataset_path,
            preprocessed_paths,
            experiments,
            cache_dir,
            n_road=args.n_road,
            n_background=args.n_background,
            seed=args.seed,
            force_rebuild=args.force_rebuild_cache,
        )

    if args.stage in ("compare_val", "all"):
        run_compare_val_stage(
            args.dataset_path,
            preprocessed_paths,
            experiments,
            output_dir,
            cache_dir,
            backend=args.backend,
            n_road=args.n_road,
            n_background=args.n_background,
            seed=args.seed,
            batch_size=args.batch_size,
            resume=args.resume,
            max_val_images=args.max_val_images,
            perm_repeats=args.perm_repeats,
            base_hyperparams=base_hp,
        )

    if args.stage in ("tune_val", "all"):
        run_tune_val_stage(
            args.dataset_path,
            preprocessed_paths,
            output_dir,
            cache_dir,
            tune_experiments=tune_exps,
            backend=args.backend,
            n_road=args.n_road,
            n_background=args.n_background,
            seed=args.seed,
            batch_size=args.batch_size,
            resume=args.resume,
            max_val_images=args.max_val_images,
        )

    if args.stage in ("eval_test", "all"):
        run_eval_test_stage(
            args.dataset_path,
            preprocessed_paths,
            experiments,
            output_dir,
            batch_size=args.batch_size,
            resume=args.resume,
            max_test_images=args.max_test_images,
        )

    if args.stage in ("report", "all"):
        run_report_stage(output_dir)

    if args.stage == "export_colab":
        bundle_dir = args.export_colab_dir or (output_dir / "colab_light_bundle")
        run_export_colab_stage(
            args.dataset_path,
            preprocessed_paths,
            experiments,
            cache_dir,
            bundle_dir,
            n_road=args.n_road,
            n_background=args.n_background,
            seed=args.seed,
            include_val_test_files=args.include_val_test_files,
        )


if __name__ == "__main__":
    main()
