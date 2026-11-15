import numpy as np
import cv2
import time

from dataset.dataset import (
    load_dataset_random,
    DATASET_FOLDER
)
from src.spatial_filters import (
    gaussian_kernel_1d,
    gaussian_laplacian_filter
)
from src.metrics import (
    fisher_separability,
    evaluate_segmentation_otsu
)

from src.common import convert_2_gray

# ============================================================
#  CONFIGURAÇÃO DO EXPERIMENTO
# ============================================================

# Valores de sigma que serão investigados.
SIGMA_VALUES = [
    0.5,
    0.8,
    1.0,
    1.2,
    1.4,
    1.6,
    2.0,
    2.5,
    3.0,
    4.0
]

# Quantidade de imagens utilizadas.
AMOUNT_IMAGES = 500

# Quantidade de bins do histograma utilizado pelo Otsu.
OTSU_BINS = 256

# Seleção aleatória do conjunto de imagens.
sampled_images, sampled_labels = load_dataset_random(
    DATASET_FOLDER,
    split="train",
    amount=AMOUNT_IMAGES
)

def evaluate_sigmas():

    # ============================================================
    # 1. ESTRUTURA DE RESULTADOS
    # ============================================================

    results = {
        sigma: {
            "kernel_size": len(gaussian_kernel_1d(sigma)),
            "fisher": [],
            "bright": {
                "iou": [],
                "precision": [],
                "recall": [],
                "f1": []
            },
            "dark": {
                "iou": [],
                "precision": [],
                "recall": [],
                "f1": []
            }
        }
        for sigma in SIGMA_VALUES
    }


    # Armazena somente a primeira imagem processada.
    # Evita manter todas as imagens intermediárias na memória.
    visualization_data = None


    # ============================================================
    # 2. PROCESSAMENTO E AVALIAÇÃO
    # ============================================================

    total_start = time.perf_counter()

    valid_images = 0

    for idx, (img_path, label_path) in enumerate(
            zip(sampled_images, sampled_labels),
            1
    ):

        image_start = time.perf_counter()

        img_raw = cv2.imread(
            img_path,
            cv2.IMREAD_UNCHANGED
        )

        lbl_raw = cv2.imread(
            label_path,
            cv2.IMREAD_UNCHANGED
        )

        if img_raw is None or lbl_raw is None:
            print(f"Imagem {idx}: falha na leitura. Ignorando.")
            continue

        curr_img = convert_2_gray(img_raw)

        curr_mask = convert_2_gray(lbl_raw)

        # Fundo = 0
        # Estradas = 1
        curr_mask = (curr_mask > 0).astype(np.uint8)

        if curr_img.shape != curr_mask.shape:
            raise ValueError(
                f"Dimensões incompatíveis: {img_path}"
            )

        valid_images += 1

        print(
            f"\nImagem {valid_images}/{len(sampled_images)}: "
            f"{img_path}"
        )

        # Armazena resultados visuais apenas para a primeira imagem.
        if visualization_data is None:
            visualization_data = {
                "path": img_path,
                "original": curr_img.copy(),
                "mask": curr_mask.copy(),
                "log": {}
            }

        # --------------------------------------------------------
        # Avaliação de cada sigma
        # --------------------------------------------------------

        for sigma in SIGMA_VALUES:

            start = time.perf_counter()

            # Aplicação manual do LoG.
            log_img = gaussian_laplacian_filter(
                curr_img,
                sigma=sigma
            )

            filter_time = time.perf_counter() - start

            # Fisher calculado sobre a resposta original do LoG.
            fisher_val = fisher_separability(
                log_img,
                curr_mask
            )

            # Otsu calculado diretamente sobre os valores float.
            otsu_results = evaluate_segmentation_otsu(
                log_img,
                curr_mask,
                bins=OTSU_BINS
            )

            results[sigma]["fisher"].append(fisher_val)

            # Guarda os resultados de cada polaridade separadamente.
            for polarity in ("bright", "dark"):

                metrics = otsu_results[polarity]

                results[sigma][polarity]["iou"].append(
                    metrics["iou"]
                )

                results[sigma][polarity]["precision"].append(
                    metrics["precision"]
                )

                results[sigma][polarity]["recall"].append(
                    metrics["recall"]
                )

                results[sigma][polarity]["f1"].append(
                    metrics["f1"]
                )

            # Guarda a resposta LoG da primeira imagem.
            if visualization_data is not None:
                if visualization_data["path"] == img_path:
                    visualization_data["log"][sigma] = log_img.copy()

            print(
                f"  Sigma={sigma:<4} | "
                f"Kernel={results[sigma]['kernel_size']:>2}x"
                f"{results[sigma]['kernel_size']:<2} | "
                f"Fisher={fisher_val:.5f} | "
                f"IoU bright={otsu_results['bright']['iou']:.4f} | "
                f"IoU dark={otsu_results['dark']['iou']:.4f} | "
                f"Tempo={filter_time:.2f}s"
            )

        image_time = time.perf_counter() - image_start

        print(f"Tempo total da imagem: {image_time:.2f}s")


    total_time = time.perf_counter() - total_start


    # ============================================================
    # 3. CONSOLIDAÇÃO DOS RESULTADOS
    # ============================================================

    def mean_std(values):
        values = np.asarray(values, dtype=np.float64)

        if values.size == 0:
            return np.nan, np.nan

        return np.mean(values), np.std(values)


    print("\n")
    print("=" * 115)
    print("RESULTADOS CONSOLIDADOS - GAUSSIANO-LAPLACIANO")
    print("=" * 115)

    print(
        f"{'Sigma':<8} | "
        f"{'Kernel':<10} | "
        f"{'Fisher':<19} | "
        f"{'Polaridade':<10} | "
        f"{'IoU':<15} | "
        f"{'Precision':<15} | "
        f"{'Recall':<15} | "
        f"{'F1':<15}"
    )

    print("-" * 115)

    for sigma in SIGMA_VALUES:

        data = results[sigma]

        fisher_mean, fisher_std = mean_std(data["fisher"])

        kernel_size = data["kernel_size"]

        for polarity in ("bright", "dark"):

            iou_mean, iou_std = mean_std(
                data[polarity]["iou"]
            )

            precision_mean, precision_std = mean_std(
                data[polarity]["precision"]
            )

            recall_mean, recall_std = mean_std(
                data[polarity]["recall"]
            )

            f1_mean, f1_std = mean_std(
                data[polarity]["f1"]
            )

            print(
                f"{sigma:<8.2f} | "
                f"{kernel_size:>2}x{kernel_size:<7} | "
                f"{fisher_mean:.4f} ± {fisher_std:.4f} | "
                f"{polarity:<10} | "
                f"{iou_mean:.4f} ± {iou_std:.4f} | "
                f"{precision_mean:.4f} ± {precision_std:.4f} | "
                f"{recall_mean:.4f} ± {recall_std:.4f} | "
                f"{f1_mean:.4f} ± {f1_std:.4f}"
            )

        print("-" * 115)


    print("=" * 115)

    print(f"Imagens processadas: {valid_images}")
    print(f"Tempo total: {total_time:.2f} segundos")
    print(f"Tempo médio por imagem: {total_time / max(valid_images, 1):.2f} segundos")


if __name__ == '__main__':
    evaluate_sigmas()