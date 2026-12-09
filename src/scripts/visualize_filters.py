"""
Gera imagens individuais e painéis comparativos dos filtros espaciais usados no
projeto (Bilateral, Sobel, LoG 0.8 e LoG 1.0) para uma imagem informada via
`--image-path` ou selecionada aleatoriamente do dataset.

Exemplos de uso:
    # 1. Selecionar uma imagem aleatória da partição `test`
    python -m src.scripts.visualize_filters --split test --seed 42

    # 2. Informar uma imagem específica por caminho
    python -m src.scripts.visualize_filters --image-path caminho/para/imagem.tiff

    # 3. Escolher diretório de saída e recorte de zoom manual (x, y)
    python -m src.scripts.visualize_filters \
        --image-path dataset/massachusetts-roads-dataset/tiff/test/26278720_15.tiff \
        --output-dir results/visualizacao_filtros \
        --crop-size 320 --crop-xy 450 250
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Literal

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset import DATASET_FOLDER, load_dataset  # noqa: E402
from src.common import convert_2_gray  # noqa: E402
from src.spatial_filters import (  # noqa: E402
    bilateral_filter_color,
    gaussian_laplacian_filter,
    sobel_features,
)


def _load_image_bgr(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem: {image_path}")
    if img.ndim == 2:
        img = np.repeat(img[..., np.newaxis], 3, axis=2)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Formato de imagem não suportado: {img.shape}")
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _normalize_positive_u8(arr: np.ndarray, *, percentile: float = 99.0) -> np.ndarray:
    """Normaliza resposta não-negativa (ex.: magnitude Sobel) para [0, 255] com corte de outliers."""
    arr = np.asarray(arr, dtype=np.float64)
    vmax = float(np.percentile(arr, percentile))
    if vmax <= 1e-12:
        vmax = float(np.max(arr))
    if vmax <= 1e-12:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = np.clip(arr / vmax, 0.0, 1.0)
    return np.rint(norm * 255.0).astype(np.uint8)


def _normalize_signed_u8(
    arr: np.ndarray,
    *,
    vlim: float | None = None,
    percentile: float = 99.0,
) -> tuple[np.ndarray, float]:
    """
    Normaliza resposta com sinal (Gx, Gy, LoG) centrada em 128:
      - 0   -> respostas fortemente negativas
      - 128 -> zero (região homogênea)
      - 255 -> respostas fortemente positivas
    """
    arr = np.asarray(arr, dtype=np.float64)
    if vlim is None:
        vlim = float(np.percentile(np.abs(arr), percentile))
        if vlim <= 1e-12:
            vlim = float(np.max(np.abs(arr)))
    if vlim <= 1e-12:
        return np.full(arr.shape, 128, dtype=np.uint8), 1.0
    norm = np.clip(arr / vlim, -1.0, 1.0)
    u8 = np.rint((norm * 0.5 + 0.5) * 255.0).astype(np.uint8)
    return u8, vlim


def _choose_crop_box(
    img_shape: tuple[int, int],
    crop_size: int,
    *,
    mask_path: Path | None = None,
    sobel_mag: np.ndarray | None = None,
    crop_xy: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Retorna (x0, y0, x1, y1) de uma região rica em estradas/bordas para visualização com zoom."""
    h, w = img_shape
    size = min(crop_size, h, w)
    if crop_xy is not None:
        x0 = max(0, min(int(crop_xy[0]), w - size))
        y0 = max(0, min(int(crop_xy[1]), h - size))
        return x0, y0, x0 + size, y0 + size

    score_map: np.ndarray | None = None
    if mask_path is not None and mask_path.is_file():
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if raw_mask is not None and raw_mask.shape == (h, w):
            score_map = (raw_mask > 0).astype(np.float32)

    if score_map is None or float(score_map.sum()) == 0.0:
        if sobel_mag is not None:
            score_map = sobel_mag.astype(np.float32)
        else:
            x0, y0 = (w - size) // 2, (h - size) // 2
            return x0, y0, x0 + size, y0 + size

    # Integral image para localizar rapidamente a janela size×size de maior densidade
    integ = cv2.integral(score_map)
    win_sums = (
        integ[size:, size:]
        - integ[:-size, size:]
        - integ[size:, :-size]
        + integ[:-size, :-size]
    )
    y0, x0 = np.unravel_index(int(np.argmax(win_sums)), win_sums.shape)
    return int(x0), int(y0), int(x0 + size), int(y0 + size)


def _save_comparison_panel(
    *,
    original_bgr: np.ndarray,
    bilateral_bgr: np.ndarray,
    sobel_mag_u8: np.ndarray,
    sobel_gx_u8: np.ndarray,
    log08_u8: np.ndarray,
    log10_u8: np.ndarray,
    title: str,
    output_path: Path,
    sigma_space: float,
    sigma_color: float,
    crop_box: tuple[int, int, int, int] | None = None,
) -> None:
    orig_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    bilat_rgb = cv2.cvtColor(bilateral_bgr, cv2.COLOR_BGR2RGB)

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        orig_rgb = orig_rgb[y0:y1, x0:x1]
        bilat_rgb = bilat_rgb[y0:y1, x0:x1]
        sobel_mag_u8 = sobel_mag_u8[y0:y1, x0:x1]
        sobel_gx_u8 = sobel_gx_u8[y0:y1, x0:x1]
        log08_u8 = log08_u8[y0:y1, x0:x1]
        log10_u8 = log10_u8[y0:y1, x0:x1]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    panels = [
        (axes[0, 0], orig_rgb, None, "Original (RGB)"),
        (
            axes[0, 1],
            bilat_rgb,
            None,
            f"Bilateral (σ_space={sigma_space:g}, σ_color={sigma_color:g})",
        ),
        (axes[0, 2], sobel_mag_u8, "gray", "Sobel — Magnitude (Gm)"),
        (axes[1, 0], sobel_gx_u8, "gray", "Sobel — Gradiente Gx (centrado em 0)"),
        (axes[1, 1], log08_u8, "gray", "LoG (σ = 0,8) — com sinal"),
        (axes[1, 2], log10_u8, "gray", "LoG (σ = 1,0) — com sinal"),
    ]

    for ax, img, cmap, subtitle in panels:
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(subtitle, fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_filter_visualizations(
    *,
    image_path: Path | None = None,
    dataset_path: Path = Path(DATASET_FOLDER),
    split: Literal["train", "val", "test"] = "test",
    seed: int | None = None,
    output_dir: Path = PROJECT_ROOT / "results" / "visualizacao_filtros",
    sigma_space: float = 1.0,
    sigma_color: float = 20.0,
    crop_size: int = 300,
    crop_xy: tuple[int, int] | None = None,
) -> Path:
    mask_path: Path | None = None

    if image_path is None:
        image_paths, label_paths = load_dataset(str(dataset_path), split=split)
        if not image_paths:
            raise FileNotFoundError(
                f"Nenhuma imagem encontrada no split '{split}' em {dataset_path}."
            )
        rng = random.Random(seed)
        idx = rng.randrange(len(image_paths))
        image_path = Path(image_paths[idx])
        mask_path = Path(label_paths[idx])
        print(f"Imagem selecionada aleatoriamente ({split}): {image_path}")
    else:
        image_path = Path(image_path)
        print(f"Imagem informada: {image_path}")

    img_bgr = _load_image_bgr(image_path)
    gray = convert_2_gray(img_bgr)

    # 1. Filtro Bilateral nos 3 canais BGR (padrão do projeto: σ_space=1.0, σ_color=20)
    print(f"Aplicando Bilateral BGR (σ_space={sigma_space}, σ_color={sigma_color})...")
    bilateral_f = bilateral_filter_color(
        img_bgr,
        sigma_space=sigma_space,
        sigma_color=sigma_color,
    )
    bilateral_u8 = np.clip(np.rint(bilateral_f), 0, 255).astype(np.uint8)

    # 2. Operador Sobel (Gx, Gy, Magnitude)
    print("Aplicando Sobel (Gx, Gy, Magnitude)...")
    gx, gy, magnitude = sobel_features(gray)
    sobel_mag_u8 = _normalize_positive_u8(magnitude, percentile=99.0)
    sobel_grad_lim = max(
        float(np.percentile(np.abs(gx), 99.0)),
        float(np.percentile(np.abs(gy), 99.0)),
    )
    sobel_gx_u8, _ = _normalize_signed_u8(gx, vlim=sobel_grad_lim)
    sobel_gy_u8, _ = _normalize_signed_u8(gy, vlim=sobel_grad_lim)

    # 3. Laplaciano do Gaussiano (LoG σ=0.8 e σ=1.0) na mesma escala simétrica para comparação justa
    print("Aplicando LoG (σ=0.8 e σ=1.0)...")
    log_08 = gaussian_laplacian_filter(gray, sigma=0.8)
    log_10 = gaussian_laplacian_filter(gray, sigma=1.0)
    shared_log_lim = max(
        float(np.percentile(np.abs(log_08), 99.0)),
        float(np.percentile(np.abs(log_10), 99.0)),
    )
    log08_u8, _ = _normalize_signed_u8(log_08, vlim=shared_log_lim)
    log10_u8, _ = _normalize_signed_u8(log_10, vlim=shared_log_lim)

    # Diretório de saída por imagem
    img_out_dir = Path(output_dir) / image_path.stem
    img_out_dir.mkdir(parents=True, exist_ok=True)

    bilat_tag = f"d{str(sigma_space).replace('.', '_')}_r{int(sigma_color)}"
    saved_files = {
        "original": img_out_dir / "01_original.png",
        "bilateral": img_out_dir / f"02_bilateral_{bilat_tag}.png",
        "sobel_magnitude": img_out_dir / "03_sobel_magnitude.png",
        "sobel_gx": img_out_dir / "03a_sobel_gx.png",
        "sobel_gy": img_out_dir / "03b_sobel_gy.png",
        "log_0_8": img_out_dir / "04_log_0_8.png",
        "log_1_0": img_out_dir / "05_log_1_0.png",
    }

    cv2.imwrite(str(saved_files["original"]), img_bgr)
    cv2.imwrite(str(saved_files["bilateral"]), bilateral_u8)
    cv2.imwrite(str(saved_files["sobel_magnitude"]), sobel_mag_u8)
    cv2.imwrite(str(saved_files["sobel_gx"]), sobel_gx_u8)
    cv2.imwrite(str(saved_files["sobel_gy"]), sobel_gy_u8)
    cv2.imwrite(str(saved_files["log_0_8"]), log08_u8)
    cv2.imwrite(str(saved_files["log_1_0"]), log10_u8)

    # Painel comparativo da imagem completa
    panel_full = img_out_dir / "00_comparativo_completo.png"
    _save_comparison_panel(
        original_bgr=img_bgr,
        bilateral_bgr=bilateral_u8,
        sobel_mag_u8=sobel_mag_u8,
        sobel_gx_u8=sobel_gx_u8,
        log08_u8=log08_u8,
        log10_u8=log10_u8,
        title=f"Comparação Visual dos Filtros Espaciais — {image_path.name}",
        output_path=panel_full,
        sigma_space=sigma_space,
        sigma_color=sigma_color,
    )

    # Painel comparativo com recorte ampliado (zoom) para destacar bordas e suavização
    if crop_size > 0:
        crop_box = _choose_crop_box(
            img_bgr.shape[:2],
            crop_size,
            mask_path=mask_path,
            sobel_mag=magnitude,
            crop_xy=crop_xy,
        )
        x0, y0, x1, y1 = crop_box
        panel_zoom = img_out_dir / f"00_comparativo_zoom_{x1 - x0}x{y1 - y0}.png"
        _save_comparison_panel(
            original_bgr=img_bgr,
            bilateral_bgr=bilateral_u8,
            sobel_mag_u8=sobel_mag_u8,
            sobel_gx_u8=sobel_gx_u8,
            log08_u8=log08_u8,
            log10_u8=log10_u8,
            title=(
                f"Comparação com Zoom ({x1 - x0}×{y1 - y0} em x={x0}, y={y0}) "
                f"— {image_path.name}"
            ),
            output_path=panel_zoom,
            sigma_space=sigma_space,
            sigma_color=sigma_color,
            crop_box=crop_box,
        )

        # Salva também recortes individuais no subdiretório zoom/
        zoom_dir = img_out_dir / "zoom"
        zoom_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(zoom_dir / "01_original_zoom.png"), img_bgr[y0:y1, x0:x1])
        cv2.imwrite(
            str(zoom_dir / f"02_bilateral_{bilat_tag}_zoom.png"),
            bilateral_u8[y0:y1, x0:x1],
        )
        cv2.imwrite(str(zoom_dir / "03_sobel_magnitude_zoom.png"), sobel_mag_u8[y0:y1, x0:x1])
        cv2.imwrite(str(zoom_dir / "04_log_0_8_zoom.png"), log08_u8[y0:y1, x0:x1])
        cv2.imwrite(str(zoom_dir / "05_log_1_0_zoom.png"), log10_u8[y0:y1, x0:x1])

    print(f"\nImagens salvas com sucesso em: {img_out_dir}")
    for p in sorted(img_out_dir.glob("*.png")):
        print(f"  - {p.name}")
    return img_out_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aplica os filtros espaciais do projeto (Bilateral, Sobel, LoG 0.8 e LoG 1.0) "
            "a uma imagem aleatória do dataset ou a uma imagem informada via --image-path "
            "e salva as imagens individuais e painéis comparativos."
        )
    )
    parser.add_argument(
        "--image-path",
        type=Path,
        default=None,
        help="Caminho da imagem de entrada. Se omitido, escolhe uma imagem aleatória do dataset.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(DATASET_FOLDER),
        help="Diretório raiz do dataset (usado quando --image-path não é informado).",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="Partição do dataset para sorteio aleatório (padrão: test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Semente opcional para tornar reproduzível a escolha aleatória.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "visualizacao_filtros",
        help="Diretório raiz onde a pasta com as imagens geradas será salva.",
    )
    parser.add_argument(
        "--sigma-space",
        type=float,
        default=1.0,
        help="Parâmetro σ_space do filtro bilateral BGR (padrão do projeto: 1.0).",
    )
    parser.add_argument(
        "--sigma-color",
        type=float,
        default=20.0,
        help="Parâmetro σ_color do filtro bilateral BGR (padrão do projeto: 20.0).",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=300,
        help="Tamanho do recorte quadrado de zoom (use 0 para desativar; padrão: 300).",
    )
    parser.add_argument(
        "--crop-xy",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="Coordenadas (x, y) do canto superior esquerdo do recorte de zoom (padrão: automático).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generate_filter_visualizations(
        image_path=args.image_path,
        dataset_path=args.dataset_path,
        split=args.split,
        seed=args.seed,
        output_dir=args.output_dir,
        sigma_space=args.sigma_space,
        sigma_color=args.sigma_color,
        crop_size=args.crop_size,
        crop_xy=tuple(args.crop_xy) if args.crop_xy is not None else None,
    )


if __name__ == "__main__":
    main()
