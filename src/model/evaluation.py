import gc
import time
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np

from dataset.dataset import load_dataset
from src.metrics import (
    ProbMomentsAccumulator,
    calculate_metrics,
    metrics_from_confusion,
)
from src.model.config import DEFAULT_BATCH_SIZE, EXPERIMENT_ORDER, THRESHOLD_GRID
from src.model.data_preparation import (
    PREPROCESSED_PATHS,
    RF_EXPERIMENTS,
    build_pixel_features,
    load_binary_mask,
    load_experiment_preprocessed,
    load_image_bgr,
    load_image_preprocessed_dict,
)
from src.model.model import RFModelWrapper, get_process_ram_mb


def verify_dataset_integrity(
    dataset_path: str | Path,
    *,
    preprocessed_paths: dict[str, Path | str] | None = None,
    experiments: Sequence[str] = EXPERIMENT_ORDER,
    check_shapes_per_split: int = 2,
) -> dict:
    """
    Executa verificações metodológicas obrigatórias antes dos experimentos:
      1. Confirma contagem de imagens em `train`, `val` e `test`.
      2. Garante disjunção estrita de IDs entre as partições (zero vazamento).
      3. Confirma existência de todos os arquivos pré-processados requeridos.
      4. Valida compatibilidade espacial (H, W) e ausência de NaN/Inf em amostra.
    """
    paths_map = PREPROCESSED_PATHS if preprocessed_paths is None else preprocessed_paths
    split_ids: dict[str, set[str]] = {}
    split_counts: dict[str, int] = {}
    split_pairs: dict[str, tuple[list[str], list[str]]] = {}

    for split in ("train", "val", "test"):
        img_paths, lbl_paths = load_dataset(str(dataset_path), split=split)
        stems = [Path(p).stem for p in img_paths]
        if len(stems) != len(set(stems)):
            raise ValueError(f"Existem nomes-base duplicados na partição '{split}'.")
        split_ids[split] = set(stems)
        split_counts[split] = len(stems)
        split_pairs[split] = (img_paths, lbl_paths)

    overlaps = {
        "train_val": sorted(split_ids["train"] & split_ids["val"]),
        "train_test": sorted(split_ids["train"] & split_ids["test"]),
        "val_test": sorted(split_ids["val"] & split_ids["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Vazamento detectado entre partições: {overlaps}")

    # Verifica indexação dos pré-processamentos necessários
    required_filters = set()
    for exp in experiments:
        cfg = RF_EXPERIMENTS[exp]
        required_filters.update(cfg["features"])
        if cfg["base"] == "bilateral":
            required_filters.add("bilateral")

    preprocessed_counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        img_paths, lbl_paths = split_pairs[split]
        expected_stems = split_ids[split]
        preprocessed_counts[split] = {}

        # Indexa cada experimento apenas o necessário via load_experiment_preprocessed
        for exp in experiments:
            idx_map = load_experiment_preprocessed(
                exp, split=split, preprocessed_paths=paths_map
            )
            for fname, index in idx_map.items():
                if fname not in preprocessed_counts[split]:
                    found_stems = {Path(k).stem for k in index.keys()}
                    missing = expected_stems - found_stems
                    if missing:
                        raise FileNotFoundError(
                            f"Pré-processamento '{fname}' incompleto em '{split}': "
                            f"faltam {len(missing)} arquivos (ex.: {sorted(missing)[:3]})."
                        )
                    preprocessed_counts[split][fname] = len(index)

        # Valida dimensões e finitude em amostra de imagens do split
        sample_exp = "E7" if "E7" in experiments else experiments[0]
        sample_idx_map = load_experiment_preprocessed(
            sample_exp, split=split, preprocessed_paths=paths_map
        )
        for img_path, lbl_path in list(zip(img_paths, lbl_paths))[:check_shapes_per_split]:
            img_bgr = load_image_bgr(img_path)
            mask = load_binary_mask(lbl_path)
            if img_bgr.shape[:2] != mask.shape:
                raise ValueError(
                    f"Dimensões incompatíveis em {img_path}: {img_bgr.shape[:2]} vs {mask.shape}"
                )
            img_pre = load_image_preprocessed_dict(sample_idx_map, img_path)
            test_indices = np.arange(min(100, img_bgr.shape[0] * img_bgr.shape[1]))
            feats = build_pixel_features(
                img_bgr,
                pixel_indices=test_indices,
                experiment=sample_exp,
                preprocessed_data=img_pre,
                image_path=img_path,
            )
            if not np.isfinite(feats).all():
                raise ValueError(f"Valores não finitos em {img_path} ({sample_exp}).")

    return {
        "split_counts": split_counts,
        "overlaps": overlaps,
        "preprocessed_counts": preprocessed_counts,
        "required_filters": sorted(required_filters),
        "status": "OK",
    }


def evaluate_sampled_split(
    model: RFModelWrapper,
    X: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict:
    """
    Avaliação diagnóstica rápida sobre conjunto amostrado (build_rf_dataset).
    NÃO substitui a avaliação por imagem completa.
    """
    t0 = time.perf_counter()
    probs = model.predict_road_proba(X)
    preds = (probs >= float(threshold)).astype(np.uint8)
    metrics = calculate_metrics(preds, y > 0)
    metrics["threshold"] = float(threshold)
    metrics["eval_time_s"] = float(time.perf_counter() - t0)
    metrics["n_samples"] = int(len(y))
    return metrics


def predict_full_image_proba(
    model: RFModelWrapper,
    image_path: str | Path,
    *,
    experiment: str,
    preprocessed_index: dict[str, dict[str, Path]],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constrói o mapa completo de probabilidade da classe estrada (H, W) float32
    para uma imagem inteira, realizando extração de features e inferência em
    lotes (`batch_size`) para manter baixo consumo de memória.
    """
    image_path = Path(image_path)
    img_bgr = load_image_bgr(image_path)
    height, width = img_bgr.shape[:2]
    total_pixels = height * width

    image_preprocessed = load_image_preprocessed_dict(preprocessed_index, image_path)

    prob_flat = np.empty(total_pixels, dtype=np.float32)

    try:
        for start in range(0, total_pixels, batch_size):
            end = min(start + batch_size, total_pixels)
            batch_indices = np.arange(start, end, dtype=np.intp)

            X_batch = build_pixel_features(
                img_bgr,
                pixel_indices=batch_indices,
                experiment=experiment,
                preprocessed_data=image_preprocessed,
                image_path=image_path,
            )
            prob_flat[start:end] = model.predict_road_proba(X_batch)
            del X_batch
    finally:
        del image_preprocessed

    return prob_flat.reshape(height, width), img_bgr


def evaluate_full_split(
    model: RFModelWrapper,
    dataset_path: str | Path,
    *,
    experiment: str,
    split: Literal["train", "val", "test"],
    thresholds: Sequence[float] = THRESHOLD_GRID,
    batch_size: int = DEFAULT_BATCH_SIZE,
    preprocessed_paths: dict[str, Path | str] | None = None,
    max_images: int | None = None,
    qualitative_indices: Sequence[int] = (),
    on_image_evaluated: Callable[..., None] | None = None,
    verbose: bool = True,
) -> dict:
    """
    Avalia o modelo sobre TODOS os pixels de TODAS as imagens da partição.

    A inferência (`predict_proba`) é executada uma única vez por imagem em lotes;
    em seguida, toda a grade `thresholds` é avaliada sobre o mapa de probabilidade
    resultante, computando:
      - Métricas globais (micro): soma de TP, TN, FP, FN de todo o split;
      - Métricas por imagem (macro): média e desvio padrão entre imagens;
      - Proporção prevista vs. real de estrada (`pred_road_ratio` / `gt_road_ratio`);
      - Tempo de inferência total e médio por imagem, além do pico de RAM.
    """
    thresholds_clean = tuple(sorted({round(float(t), 4) for t in thresholds}))
    if not thresholds_clean:
        raise ValueError("A lista de limiares (`thresholds`) não pode estar vazia.")

    image_paths, label_paths = load_dataset(str(dataset_path), split=split)
    if max_images is not None:
        image_paths = image_paths[:max_images]
        label_paths = label_paths[:max_images]

    if not image_paths:
        raise ValueError(f"Nenhuma imagem encontrada na partição '{split}'.")

    preprocessed_index = load_experiment_preprocessed(
        experiment,
        split=split,
        preprocessed_paths=preprocessed_paths,
    )

    global_conf = {
        t: {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        for t in thresholds_clean
    }
    per_image_by_threshold: dict[float, list[dict]] = {
        t: [] for t in thresholds_clean
    }

    qualitative_set = set(qualitative_indices)
    qualitative_samples: list[dict] = []
    prob_acc = ProbMomentsAccumulator()
    per_image_descriptive: list[dict] = []

    peak_ram_mb = get_process_ram_mb()
    total_pixels = 0
    total_inference_s = 0.0

    for idx, (img_path, lbl_path) in enumerate(zip(image_paths, label_paths)):
        img_id = Path(img_path).stem
        t_img0 = time.perf_counter()

        prob_map, img_bgr = predict_full_image_proba(
            model,
            img_path,
            experiment=experiment,
            preprocessed_index=preprocessed_index,
            batch_size=batch_size,
        )
        gt_mask = load_binary_mask(lbl_path)

        if prob_map.shape != gt_mask.shape:
            raise ValueError(
                f"Dimensões incompatíveis na avaliação: {img_path} | "
                f"Pred={prob_map.shape} vs GT={gt_mask.shape}"
            )

        gt_bool = gt_mask > 0
        img_infer_s = time.perf_counter() - t_img0
        total_inference_s += img_infer_s
        total_pixels += int(gt_bool.size)

        img_desc = prob_acc.update(prob_map, gt_bool)
        per_image_descriptive.append({"image_id": img_id, **img_desc})

        for t in thresholds_clean:
            pred_bool = prob_map >= t
            m = calculate_metrics(pred_bool, gt_bool)

            global_conf[t]["tp"] += m["tp"]
            global_conf[t]["tn"] += m["tn"]
            global_conf[t]["fp"] += m["fp"]
            global_conf[t]["fn"] += m["fn"]

            per_image_by_threshold[t].append(
                {
                    "image_id": img_id,
                    "threshold": t,
                    **m,
                    "inference_time_s": float(img_infer_s),
                }
            )

        if idx in qualitative_set:
            qualitative_samples.append(
                {
                    "image_id": img_id,
                    "image_path": str(img_path),
                    "img_bgr": img_bgr.copy(),
                    "gt_mask": gt_mask.copy(),
                    "prob_map": prob_map.copy(),
                }
            )

        if on_image_evaluated is not None:
            on_image_evaluated(
                idx=idx,
                image_id=img_id,
                img_bgr=img_bgr,
                gt_mask=gt_mask,
                prob_map=prob_map,
            )

        current_ram = get_process_ram_mb()
        if current_ram > peak_ram_mb:
            peak_ram_mb = current_ram

        if verbose:
            mid_t = 0.50 if 0.50 in per_image_by_threshold else thresholds_clean[0]
            last_m = per_image_by_threshold[mid_t][-1]
            print(
                f"  [{split.upper()} {idx + 1:02d}/{len(image_paths):02d}] "
                f"{img_id} | t={mid_t:.2f} | "
                f"F1={last_m['f1']:.4f} | IoU={last_m['iou']:.4f} | "
                f"P={last_m['precision']:.4f} | R={last_m['recall']:.4f} | "
                f"Road%={last_m['pred_road_ratio']*100:.2f}% "
                f"(GT {last_m['gt_road_ratio']*100:.2f}%) | {img_infer_s:.2f}s"
            )

        del prob_map, img_bgr, gt_mask, gt_bool
        gc.collect()

    # Consolida tabela por limiar (Global + Macro)
    threshold_summary: list[dict] = []
    macro_keys = ("precision", "recall", "f1", "iou", "pred_road_ratio", "gt_road_ratio")

    for t in thresholds_clean:
        c = global_conf[t]
        glob = metrics_from_confusion(c["tp"], c["tn"], c["fp"], c["fn"])

        img_rows = per_image_by_threshold[t]
        macro_stats = {}
        for k in macro_keys:
            vals = np.asarray([r[k] for r in img_rows], dtype=np.float64)
            macro_stats[f"{k}_macro_mean"] = float(np.mean(vals))
            macro_stats[f"{k}_macro_std"] = float(np.std(vals))

        threshold_summary.append(
            {
                "experiment": experiment,
                "split": split,
                "threshold": t,
                **glob,
                **macro_stats,
            }
        )

    prob_descriptive_summary = prob_acc.finalize()
    desc_keys = (
        "prob_mean",
        "prob_std",
        "prob_skewness",
        "prob_excess_kurtosis",
        "pred_entropy_mean",
        "pred_entropy_road_mean",
        "pred_entropy_bg_mean",
    )
    for k in desc_keys:
        vals = [r[k] for r in per_image_descriptive if r[k] is not None]
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            prob_descriptive_summary[f"{k}_macro_mean"] = float(np.mean(arr))
            prob_descriptive_summary[f"{k}_macro_std"] = float(np.std(arr))
        else:
            prob_descriptive_summary[f"{k}_macro_mean"] = None
            prob_descriptive_summary[f"{k}_macro_std"] = None

    return {
        "experiment": experiment,
        "split": split,
        "thresholds": thresholds_clean,
        "threshold_summary": threshold_summary,
        "per_image_by_threshold": per_image_by_threshold,
        "prob_descriptive_summary": prob_descriptive_summary,
        "per_image_descriptive": per_image_descriptive,
        "timing": {
            "n_images": len(image_paths),
            "total_pixels": total_pixels,
            "total_inference_s": float(total_inference_s),
            "mean_inference_per_image_s": float(total_inference_s / len(image_paths)),
            "peak_ram_mb": float(peak_ram_mb),
        },
        "qualitative_samples": qualitative_samples,
    }


def select_best_threshold(
    threshold_summary: list[dict],
    *,
    metric: Literal["f1", "iou"] = "f1",
    default_threshold: float = 0.50,
) -> dict:
    """
    Seleciona o limiar ótimo a partir dos resultados em `val` segundo `metric`
    (F1 ou IoU global — matematicamente equivalentes em segmentação binária)
    e retorna também o registro correspondente ao limiar padrão (`0.50`).
    """
    if not threshold_summary:
        raise ValueError("`threshold_summary` está vazio.")

    best_row = max(
        threshold_summary,
        key=lambda row: (row[metric], -abs(row["threshold"] - default_threshold)),
    )

    default_row = min(
        threshold_summary,
        key=lambda row: abs(row["threshold"] - default_threshold),
    )

    return {
        "best_threshold": float(best_row["threshold"]),
        "best_metrics": best_row,
        "default_threshold": float(default_row["threshold"]),
        "default_metrics": default_row,
        "selection_metric": metric,
    }
