import datetime as dt
import json
import platform
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.metrics import binary_prediction_entropy, calculate_metrics, descriptive_prob_stats  # noqa: E402
from src.model.config import (  # noqa: E402
    BILATERAL_EXPERIMENTS,
    EXPERIMENT_DESCRIPTIONS,
    EXPERIMENT_ORDER,
    ORIGINAL_EXPERIMENTS,
)
from src.model.model import get_gpu_info, is_cuml_available  # noqa: E402


def save_json(data: dict | list, filepath: str | Path) -> Path:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    return filepath


def save_dataframe(df: pd.DataFrame, filepath: str | Path) -> Path:
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    return filepath


def merge_and_save_dataframe(
    new_df: pd.DataFrame,
    filepath: str | Path,
    *,
    key_columns: str | list[str] | tuple[str, ...] = "experiment",
    experiment_order: tuple[str, ...] = EXPERIMENT_ORDER,
) -> pd.DataFrame:
    """
    Mescla `new_df` com o CSV já existente em `filepath` (se houver), preservando
    linhas de outros experimentos/chaves, atualizando chaves reexecutadas
    (`keep="last"`) e ordenando pela ordem canônica `experiment_order` (E1..E10).
    """
    filepath = Path(filepath)
    keys = [key_columns] if isinstance(key_columns, str) else list(key_columns)

    frames: list[pd.DataFrame] = []
    if filepath.exists() and filepath.stat().st_size > 0:
        try:
            existing_df = pd.read_csv(filepath)
            if not existing_df.empty:
                frames.append(existing_df)
        except pd.errors.EmptyDataError:
            pass

    if new_df is not None and not new_df.empty:
        frames.append(new_df)

    if not frames:
        merged_df = new_df.copy() if new_df is not None else pd.DataFrame()
    else:
        merged_df = pd.concat(frames, ignore_index=True)
        valid_keys = [k for k in keys if k in merged_df.columns]
        if valid_keys:
            merged_df = merged_df.drop_duplicates(subset=valid_keys, keep="last")
        if "experiment" in merged_df.columns:
            order_map = {exp: idx for idx, exp in enumerate(experiment_order)}
            sort_cols = ["_exp_rank"] + [k for k in valid_keys if k != "experiment"]
            merged_df = (
                merged_df.assign(
                    _exp_rank=merged_df["experiment"].map(
                        lambda e: order_map.get(str(e), len(order_map))
                    )
                )
                .sort_values(sort_cols, kind="mergesort")
                .drop(columns=["_exp_rank"])
                .reset_index(drop=True)
            )

    save_dataframe(merged_df, filepath)
    return merged_df


def merge_and_save_json_dict(
    new_data: dict,
    filepath: str | Path,
    *,
    experiment_order: tuple[str, ...] = EXPERIMENT_ORDER,
) -> dict:
    """
    Mescla `new_data` com o dicionário JSON existente em `filepath`,
    preservando chaves de outros experimentos e ordenando por `experiment_order`.
    """
    filepath = Path(filepath)
    merged: dict = {}
    if filepath.exists() and filepath.stat().st_size > 0:
        with open(filepath, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                merged.update(loaded)
    merged.update(new_data)
    order_map = {exp: idx for idx, exp in enumerate(experiment_order)}
    ordered = dict(
        sorted(
            merged.items(),
            key=lambda kv: (order_map.get(str(kv[0]), len(order_map)), str(kv[0])),
        )
    )
    save_json(ordered, filepath)
    return ordered


def collect_run_metadata(extra: dict | None = None) -> dict:
    """Coleta metadados de ambiente e execução para reprodutibilidade."""
    meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "opencv_version": cv2.__version__,
        "sklearn_version": sklearn.__version__,
        "cuml_available": is_cuml_available(),
        "gpu_info": get_gpu_info(),
    }
    if extra:
        meta.update(extra)
    return meta


def build_error_map(pred_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    """
    Gera mapa visual RGB de erros de segmentação:
      - Preto (0, 0, 0): Verdadeiro Negativo (TN - fundo correto)
      - Verde (46, 204, 113): Verdadeiro Positivo (TP - estrada correta)
      - Vermelho (231, 76, 60): Falso Positivo (FP - fundo previsto como estrada)
      - Azul (52, 152, 219): Falso Negativo (FN - estrada perdida)
    """
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0

    error_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    error_rgb[np.logical_and(pred, gt)] = (46, 204, 113)
    error_rgb[np.logical_and(pred, ~gt)] = (231, 76, 60)
    error_rgb[np.logical_and(~pred, gt)] = (52, 152, 219)
    return error_rgb


def save_qualitative_panel(
    img_bgr: np.ndarray,
    gt_mask: np.ndarray,
    prob_map: np.ndarray,
    *,
    threshold: float,
    title: str,
    output_path: str | Path,
    downsample_max_side: int = 750,
) -> Path:
    """
    Salva painel qualitativo com 6 visualizações lado a lado:
      1. Imagem Aérea Original (RGB)
      2. Máscara Ground Truth
      3. Mapa de Probabilidade (estrada)
      4. Mapa de Incerteza (Entropia Binária H(p))
      5. Máscara Predita (limiar aplicado)
      6. Mapa de Erros (TP=Verde, FP=Vermelho, FN=Azul)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pred_mask = (prob_map >= threshold).astype(np.uint8)
    metrics = calculate_metrics(pred_mask > 0, gt_mask > 0)
    entropy_map = binary_prediction_entropy(prob_map).astype(np.float32)
    desc = descriptive_prob_stats(prob_map, gt_mask)
    error_rgb = build_error_map(pred_mask, gt_mask)

    img_rgb = np.clip(img_bgr[:, :, ::-1], 0, 255).astype(np.uint8)

    h, w = gt_mask.shape
    scale = min(1.0, downsample_max_side / max(h, w))
    if scale < 1.0:
        new_size = (int(w * scale), int(h * scale))
        img_rgb = cv2.resize(img_rgb, new_size, interpolation=cv2.INTER_AREA)
        gt_disp = cv2.resize(
            (gt_mask > 0).astype(np.uint8) * 255,
            new_size,
            interpolation=cv2.INTER_NEAREST,
        )
        prob_disp = cv2.resize(prob_map, new_size, interpolation=cv2.INTER_AREA)
        ent_disp = cv2.resize(entropy_map, new_size, interpolation=cv2.INTER_AREA)
        pred_disp = cv2.resize(
            pred_mask * 255, new_size, interpolation=cv2.INTER_NEAREST
        )
        error_disp = cv2.resize(error_rgb, new_size, interpolation=cv2.INTER_NEAREST)
    else:
        gt_disp = (gt_mask > 0).astype(np.uint8) * 255
        prob_disp = prob_map
        ent_disp = entropy_map
        pred_disp = pred_mask * 255
        error_disp = error_rgb

    fig, axes = plt.subplots(1, 6, figsize=(26, 4.8))
    axes[0].imshow(img_rgb)
    axes[0].set_title("Imagem Original (RGB)", fontsize=10)

    axes[1].imshow(gt_disp, cmap="gray")
    axes[1].set_title("Ground Truth", fontsize=10)

    im_prob = axes[2].imshow(prob_disp, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_title("Probabilidade (Estrada)", fontsize=10)
    fig.colorbar(im_prob, ax=axes[2], fraction=0.046, pad=0.04)

    im_ent = axes[3].imshow(ent_disp, cmap="magma", vmin=0.0, vmax=1.0)
    axes[3].set_title("Incerteza H(p)", fontsize=10)
    fig.colorbar(im_ent, ax=axes[3], fraction=0.046, pad=0.04)

    axes[4].imshow(pred_disp, cmap="gray")
    axes[4].set_title(f"Predição (t={threshold:.2f})", fontsize=10)

    axes[5].imshow(error_disp)
    axes[5].set_title("Erros (TP:Verde | FP:Verm | FN:Azul)", fontsize=10)

    for ax in axes:
        ax.axis("off")

    subtitle = (
        f"{title}  |  F1={metrics['f1']:.4f}  IoU={metrics['iou']:.4f}  "
        f"H_mean={desc['pred_entropy_mean']:.4f}  "
        f"Skew={desc['prob_skewness']:.2f}  Kurt={desc['prob_excess_kurtosis']:.2f}  "
        f"Road%={metrics['pred_road_ratio']*100:.2f}% (GT {metrics['gt_road_ratio']*100:.2f}%)"
    )
    fig.suptitle(subtitle, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _sort_experiments_df(df: pd.DataFrame) -> pd.DataFrame:
    order_map = {exp: i for i, exp in enumerate(EXPERIMENT_ORDER)}
    out = df.copy()
    out["_ord"] = out["experiment"].map(lambda e: order_map.get(e, 999))
    out = out.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    return out


def plot_experiment_comparison(
    summary_df: pd.DataFrame,
    *,
    split_label: str,
    output_dir: str | Path,
) -> list[Path]:
    """Gera gráficos comparativos de F1/IoU, Precision/Recall, Road Ratio e custo."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = _sort_experiments_df(summary_df)
    saved: list[Path] = []

    if df.empty:
        return saved

    x = np.arange(len(df))
    labels = [
        f"{e}\n({EXPERIMENT_DESCRIPTIONS.get(e, e)})"
        for e in df["experiment"]
    ]

    # 1. F1-score e IoU
    fig, ax = plt.subplots(figsize=(13, 5.5))
    width = 0.38
    b1 = ax.bar(x - width / 2, df["f1"], width, label="F1-score (global)", color="#2E86AB")
    b2 = ax.bar(x + width / 2, df["iou"], width, label="IoU (global)", color="#F18F01")
    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, min(1.05, max(0.3, float(df[["f1", "iou"]].max().max()) * 1.18)))
    ax.set_ylabel("Pontuação")
    ax.set_title(f"Comparação dos Experimentos E1–E10 — F1-score e IoU ({split_label})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    p1 = output_dir / f"comparison_f1_iou_{split_label.lower()}.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Precision, Recall e Proporção de Estrada
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    b_p = ax1.bar(x - width / 2, df["precision"], width, label="Precision", color="#3B9B6D")
    b_r = ax1.bar(x + width / 2, df["recall"], width, label="Recall", color="#C73E1D")
    ax1.bar_label(b_p, fmt="%.3f", padding=2, fontsize=8)
    ax1.bar_label(b_r, fmt="%.3f", padding=2, fontsize=8)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Pontuação")
    ax1.set_title(f"Precision, Recall e Proporção de Pixels Previstos como Estrada ({split_label})")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    b_pr = ax2.bar(
        x, df["pred_road_ratio"] * 100.0, width=0.5, label="Estrada prevista (%)", color="#6C5CE7"
    )
    ax2.bar_label(b_pr, fmt="%.2f%%", padding=2, fontsize=8)
    gt_ratio = float(df["gt_road_ratio"].iloc[0]) * 100.0
    ax2.axhline(
        gt_ratio,
        color="#2D3436",
        linestyle="--",
        linewidth=1.5,
        label=f"Ground Truth ({gt_ratio:.2f}%)",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylabel("Pixels de estrada (%)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend()
    fig.tight_layout()
    p2 = output_dir / f"comparison_precision_recall_ratio_{split_label.lower()}.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Custo computacional (se colunas estiverem presentes)
    if {"train_time_s", "mean_inference_per_image_s"}.issubset(df.columns):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        ax1.bar(df["experiment"], df["train_time_s"], color="#457B9D")
        ax1.set_title("Tempo de Treinamento (s)")
        ax1.set_ylabel("Segundos")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        ax2.bar(df["experiment"], df["mean_inference_per_image_s"], color="#E76F51")
        ax2.set_title(f"Tempo Médio de Inferência por Imagem ({split_label})")
        ax2.set_ylabel("Segundos / imagem")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        p3 = output_dir / f"computational_cost_{split_label.lower()}.png"
        fig.savefig(p3, dpi=220, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    return saved


def plot_descriptive_uncertainty(
    summary_df: pd.DataFrame,
    *,
    split_label: str,
    output_dir: str | Path,
) -> Path | None:
    """
    Gera gráfico comparativo da análise descritiva do mapa de probabilidades:
      1. Entropia binária média das predições (geral, estrada e fundo);
      2. Assimetria (`prob_skewness`);
      3. Curtose em excesso (`prob_excess_kurtosis`).
    """
    required = {"pred_entropy_mean", "prob_skewness", "prob_excess_kurtosis"}
    if summary_df is None or summary_df.empty or not required.issubset(summary_df.columns):
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = _sort_experiments_df(summary_df)
    x = np.arange(len(df))
    labels = df["experiment"].tolist()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # 1. Entropia de predição (geral + classes se disponíveis)
    ax = axes[0]
    if {"pred_entropy_road_mean", "pred_entropy_bg_mean"}.issubset(df.columns) and df["pred_entropy_road_mean"].notna().all():
        w = 0.27
        ax.bar(x - w, df["pred_entropy_mean"], w, label="Global", color="#264653")
        ax.bar(x, df["pred_entropy_road_mean"], w, label="Estrada (GT=1)", color="#E76F51")
        ax.bar(x + w, df["pred_entropy_bg_mean"], w, label="Fundo (GT=0)", color="#2A9D8F")
        ax.legend(fontsize=8)
    else:
        ax.bar(x, df["pred_entropy_mean"], width=0.55, color="#264653")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Entropia binária média (bits)")
    ax.set_title(f"Incerteza Média H(p) ({split_label})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 2. Assimetria
    ax = axes[1]
    b_sk = ax.bar(x, df["prob_skewness"], width=0.55, color="#457B9D")
    ax.bar_label(b_sk, fmt="%.2f", padding=2, fontsize=8)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Assimetria (Skewness)")
    ax.set_title(f"Assimetria de prob_map ({split_label})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Curtose em excesso
    ax = axes[2]
    b_ku = ax.bar(x, df["prob_excess_kurtosis"], width=0.55, color="#8E44AD")
    ax.bar_label(b_ku, fmt="%.2f", padding=2, fontsize=8)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Curtose em excesso")
    ax.set_title(f"Curtose de prob_map ({split_label})")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path = output_dir / f"descriptive_uncertainty_{split_label.lower()}.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_threshold_curves(
    threshold_curves_by_exp: dict[str, pd.DataFrame],
    *,
    output_path: str | Path,
) -> Path | None:
    """Plota curvas F1-score e IoU vs. limiar de probabilidade em `val`."""
    if not threshold_curves_by_exp:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    ordered_exps = [e for e in EXPERIMENT_ORDER if e in threshold_curves_by_exp]

    for exp in ordered_exps:
        df = threshold_curves_by_exp[exp].sort_values("threshold")
        ls = "-" if exp in ORIGINAL_EXPERIMENTS else "--"
        ax1.plot(df["threshold"], df["f1"], linestyle=ls, marker="o", markersize=3, label=exp)
        ax2.plot(df["threshold"], df["iou"], linestyle=ls, marker="o", markersize=3, label=exp)

    ax1.axvline(0.50, color="gray", linestyle=":", alpha=0.7)
    ax2.axvline(0.50, color="gray", linestyle=":", alpha=0.7)
    ax1.set_title("F1-score vs. Limiar de Classificação (val)")
    ax2.set_title("IoU vs. Limiar de Classificação (val)")
    ax1.set_xlabel("Limiar de probabilidade (threshold)")
    ax2.set_xlabel("Limiar de probabilidade (threshold)")
    ax1.set_ylabel("F1-score (global)")
    ax2.set_ylabel("IoU (global)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(ncol=2, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_importances(
    importances_by_exp: dict[str, pd.DataFrame],
    *,
    output_path: str | Path,
) -> Path | None:
    """Gera grade de gráficos de importância das características por experimento."""
    ordered_exps = [e for e in EXPERIMENT_ORDER if e in importances_by_exp]
    if not ordered_exps:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(ordered_exps)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 3.1 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, exp in zip(axes_flat, ordered_exps):
        df = importances_by_exp[exp]
        has_mdi = "mdi_importance" in df.columns and df["mdi_importance"].notna().any()
        col = "mdi_importance" if has_mdi else "perm_f1_drop_mean"
        metric_lbl = "Importância (MDI)" if has_mdi else "Queda F1 (Permutation)"

        vals = df[col].fillna(0.0).to_numpy()
        names = df["feature_name"].tolist()
        y_pos = np.arange(len(names))
        ax.barh(y_pos, vals, color="#2A9D8F")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(metric_lbl, fontsize=8.5)
        ax.set_title(f"{exp} — {EXPERIMENT_DESCRIPTIONS.get(exp, exp)}", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    for ax in axes_flat[len(ordered_exps):]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_research_summary_markdown(
    *,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    tuning_df: pd.DataFrame | None,
    output_path: str | Path,
) -> Path:
    """
    Gera relatório Markdown consolidado com tabelas de `val`/`test` e análise
    estruturada direcionada às 6 perguntas da Seção 9 da documentação.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Relatório Consolidado — Experimentos Random Forest (E1–E10)",
        "",
    ]

    ref_df = test_df if (test_df is not None and not test_df.empty) else val_df
    ref_split = "test" if (test_df is not None and not test_df.empty) else "val"

    def _df_to_md(df: pd.DataFrame) -> str:
        cols = [
            c
            for c in [
                "experiment",
                "threshold",
                "f1",
                "iou",
                "precision",
                "recall",
                "pred_road_ratio",
                "gt_road_ratio",
                "f1_macro_mean",
                "iou_macro_mean",
                "train_time_s",
                "mean_inference_per_image_s",
            ]
            if c in df.columns
        ]
        sub = _sort_experiments_df(df)[cols].copy()
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = []
        for _, row in sub.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                vals.append(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
            body.append("| " + " | ".join(vals) + " |")
        return "\n".join([header, sep, *body])

    if val_df is not None and not val_df.empty:
        lines += ["## 1. Resultados em Validação (`val` — imagens completas)", "", _df_to_md(val_df), ""]

    if test_df is not None and not test_df.empty:
        lines += ["## 2. Resultados Finais em Teste (`test` — imagens completas)", "", _df_to_md(test_df), ""]

    if tuning_df is not None and not tuning_df.empty:
        lines += ["## 3. Otimização de Hiperparâmetros (`val`)", ""]
        top_t = tuning_df.sort_values("f1", ascending=False).head(10)
        t_cols = [c for c in ["experiment", "config_name", "threshold", "f1", "iou", "precision", "recall", "train_time_s"] if c in top_t.columns]
        lines.append("| " + " | ".join(t_cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(t_cols)) + " |")
        for _, r in top_t.iterrows():
            vals = [f"{r[c]:.4f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in t_cols]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    if ref_df is not None and not ref_df.empty:
        desc_cols = [
            c
            for c in (
                "experiment",
                "pred_entropy_mean",
                "pred_entropy_road_mean",
                "pred_entropy_bg_mean",
                "prob_mean",
                "prob_std",
                "prob_skewness",
                "prob_excess_kurtosis",
            )
            if c in ref_df.columns
        ]
        if len(desc_cols) > 1:
            sub_d = _sort_experiments_df(ref_df)[desc_cols]
            lines += [f"## 4. Análise Descritiva da Incerteza do Modelo (`prob_map` em `{ref_split}`)", ""]
            lines.append("| " + " | ".join(desc_cols) + " |")
            lines.append("| " + " | ".join(["---"] * len(desc_cols)) + " |")
            for _, r in sub_d.iterrows():
                vals = [
                    f"{r[c]:.4f}" if isinstance(r[c], (float, np.floating)) and pd.notna(r[c]) else str(r[c])
                    for c in desc_cols
                ]
                lines.append("| " + " | ".join(vals) + " |")
            lines.append("")

        by_exp = {r["experiment"]: r for _, r in ref_df.iterrows()}

        def _delta(a: str, b: str, col: str = "f1") -> str:
            if a in by_exp and b in by_exp:
                da = float(by_exp[a][col])
                db = float(by_exp[b][col])
                diff = da - db
                sign = "+" if diff >= 0 else ""
                return f"{a}={da:.4f} vs {b}={db:.4f} ({sign}{diff:.4f})"
            return "dados pendentes"

        lines += [
            f"## 5. Análise das 6 Perguntas de Pesquisa (base: `{ref_split}`)",
            "",
            f"1. **Sobel melhora a segmentação?** F1: {_delta('E2', 'E1', 'f1')} | IoU: {_delta('E2', 'E1', 'iou')}.",
            f"2. **Respostas LoG contribuem?** E3 vs E1 (F1): {_delta('E3', 'E1', 'f1')} | E4 vs E1 (F1): {_delta('E4', 'E1', 'f1')}.",
            f"3. **LoG(0.8) + LoG(1.0) simultâneos agregam?** E5 vs E3 (F1): {_delta('E5', 'E3', 'f1')} | E5 vs E4 (F1): {_delta('E5', 'E4', 'f1')}.",
            f"4. **Filtro bilateral melhora como imagem-base?** E6 vs E1 (F1): {_delta('E6', 'E1', 'f1')} | IoU: {_delta('E6', 'E1', 'iou')}.",
            f"5. **Características adicionais úteis pós-bilateral?** E7 vs E6: {_delta('E7', 'E6', 'f1')} | E8 vs E6: {_delta('E8', 'E6', 'f1')} | E9 vs E6: {_delta('E9', 'E6', 'f1')} | E10 vs E6: {_delta('E10', 'E6', 'f1')}.",
            "6. **Características redundantes ou prejudiciais?** Verificar em conjunto os deltas acima e os arquivos em `feature_importances/`.",
            "",
        ]

        # Comparação agregada Original (E1-E5) vs Bilateral (E6-E10)
        orig_rows = ref_df[ref_df["experiment"].isin(ORIGINAL_EXPERIMENTS)]
        bila_rows = ref_df[ref_df["experiment"].isin(BILATERAL_EXPERIMENTS)]
        if not orig_rows.empty and not bila_rows.empty:
            lines.append(
                f"- **Média F1 Original (E1–E5):** {orig_rows['f1'].mean():.4f} | "
                f"**Média F1 Bilateral (E6–E10):** {bila_rows['f1'].mean():.4f}"
            )
            lines.append(
                f"- **Média IoU Original (E1–E5):** {orig_rows['iou'].mean():.4f} | "
                f"**Média IoU Bilateral (E6–E10):** {bila_rows['iou'].mean():.4f}"
            )
            lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
