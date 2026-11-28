import numpy as np


# ============================================================
#  SEPARABILIDADE DE FISHER
# ============================================================

def fisher_separability(img, mask):
    img = np.asarray(img, dtype=np.float64)
    mask = np.asarray(mask)

    if img.ndim != 2:
        raise ValueError("A imagem deve ser 2D.")

    if img.shape != mask.shape:
        raise ValueError("Imagem e máscara devem possuir dimensões iguais.")

    road_pixels = img[mask > 0]
    background_pixels = img[mask == 0]

    if road_pixels.size == 0 or background_pixels.size == 0:
        raise ValueError("A máscara precisa conter as duas classes.")

    mean_road = np.mean(road_pixels)
    mean_background = np.mean(background_pixels)

    var_road = np.var(road_pixels)
    var_background = np.var(background_pixels)

    denominator = var_road + var_background

    if denominator == 0:
        return 0.0 if mean_road == mean_background else np.inf

    return (
            (mean_road - mean_background)**2
            / denominator
    )


# ============================================================
#  LIMIARIZAÇÃO DE OTSU PARA FLOAT
# ============================================================

def otsu_threshold_float(img, *, bins=256):
    """
    Calcula manualmente o limiar de Otsu para imagens float.

    Não realiza:
        - clipping;
        - conversão para uint8;
        - normalização min-max.

    O histograma é construído diretamente sobre o intervalo
    de valores da imagem.
    """
    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 2:
        raise ValueError("A imagem deve ser 2D.")

    if not np.all(np.isfinite(img)):
        raise ValueError("A imagem contém valores não finitos.")

    if bins < 2:
        raise ValueError("bins deve ser maior ou igual a 2.")

    if img.size == 0:
        raise ValueError("Imagem vazia.")

    if np.min(img) == np.max(img):
        return float(np.min(img))

    histogram, edges = np.histogram(
        img.ravel(),
        bins=bins
    )

    probabilities = histogram.astype(np.float64)

    probabilities /= probabilities.sum()

    centers = (edges[:-1] + edges[1:]) / 2

    omega = np.cumsum(probabilities)

    mu = np.cumsum(
        probabilities * centers
    )

    mu_total = mu[-1]

    denominator = omega * (1.0 - omega)

    variance_between = np.zeros(
        bins,
        dtype=np.float64
    )

    valid = denominator > 0

    variance_between[valid] = (
            (mu_total * omega[valid] - mu[valid])**2
            / denominator[valid]
    )

    index = np.argmax(variance_between)

    return float(edges[index + 1])

# ============================================================
#  Precision, Recall, F1 e IoU
# ============================================================

def precision(tp, fp):
    return (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

def recall(tp, fn):
    return (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

def f1(precision, recall):
    return (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

def iou(tp, fp, fn):
    return (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0
        else 0.0
    )

# ============================================================
#  MÉTRICAS DE SEGMENTAÇÃO
# ============================================================

def metrics_from_confusion(tp: int, tn: int, fp: int, fn: int) -> dict:
    """
    Calcula as métricas de segmentação a partir das contagens
    da matriz de confusão (TP, TN, FP, FN).

    Inclui também a proporção prevista de estrada (pred_road_ratio),
    a proporção real no ground truth (gt_road_ratio) e sua diferença.
    """
    tp = int(tp)
    tn = int(tn)
    fp = int(fp)
    fn = int(fn)

    precision_m = float(precision(tp, fp))
    recall_m = float(recall(tp, fn))
    f1_m = float(f1(precision_m, recall_m))
    iou_m = float(iou(tp, fp, fn))

    total = tp + tn + fp + fn
    pred_road_ratio = float((tp + fp) / total) if total > 0 else 0.0
    gt_road_ratio = float((tp + fn) / total) if total > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision_m,
        "recall": recall_m,
        "f1": f1_m,
        "iou": iou_m,
        "pred_road_ratio": pred_road_ratio,
        "gt_road_ratio": gt_road_ratio,
        "road_ratio_error": pred_road_ratio - gt_road_ratio,
    }


def calculate_metrics(pred, gt):
    """
    Calcula:
        - True Positive
        - True Negative
        - False Positive
        - False Negative
        - Precision
        - Recall
        - F1-score
        - IoU
        - Proporção de pixels previstos e reais de estrada
    """
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)

    if pred.shape != gt.shape:
        raise ValueError("Predição e ground truth devem ter o mesmo formato.")

    tp = int(np.logical_and(pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    return metrics_from_confusion(tp, tn, fp, fn)


# ============================================================
#  AVALIAÇÃO DE OTSU
# ============================================================

def evaluate_segmentation_otsu(
        img,
        mask,
        *,
        bins=256
):
    """
    Avalia as duas polaridades do Otsu.

    bright:
        Pixels acima do limiar são estrada.

    dark:
        Pixels iguais ou abaixo do limiar são estrada.

    Retorna os resultados separadamente.
    """
    img = np.asarray(img, dtype=np.float64)

    gt = np.asarray(mask) > 0

    if img.shape != gt.shape:
        raise ValueError("Imagem e máscara devem possuir dimensões iguais.")

    threshold = otsu_threshold_float(
        img,
        bins=bins
    )

    # Pixels mais claros
    pred_bright = img > threshold

    # Pixels mais escuros
    pred_dark = img <= threshold

    metrics_bright = calculate_metrics(
        pred_bright,
        gt
    )

    metrics_dark = calculate_metrics(
        pred_dark,
        gt
    )

    return {
        "threshold": threshold,

        "bright": metrics_bright,
        "dark": metrics_dark
    }

def foreground_ratio(mask):
    """
    Calcula a proporção de pixels pertencentes ao foreground.

    Parâmetros
    ----------
    mask : np.ndarray
        Máscara binária ou imagem contendo valores de foreground/background.

    Retorno
    -------
    float
        Proporção de pixels classificados como foreground.
    """
    mask = np.asarray(mask) > 0

    return np.mean(mask)