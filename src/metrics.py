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


# ============================================================
#  ANÁLISE DESCRITIVA DA INCERTEZA DO MODELO (prob_map)
# ============================================================

def binary_prediction_entropy(prob_map) -> np.ndarray:
    """
    Calcula a entropia binária de Shannon pixel a pixel (em bits, base 2):
        H(p) = -p * log2(p) - (1 - p) * log2(1 - p)

    Retorna array float64 no intervalo [0.0, 1.0], onde:
      - 0.0 indica certeza absoluta (p = 0 ou p = 1);
      - 1.0 indica incerteza máxima (p = 0.5).
    """
    p = np.clip(np.asarray(prob_map, dtype=np.float64), 0.0, 1.0)
    entropy = np.zeros_like(p, dtype=np.float64)
    interior = (p > 0.0) & (p < 1.0)
    pm = p[interior]
    entropy[interior] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return entropy


def _central_moments_1d(values: np.ndarray) -> tuple[int, float, float, float, float]:
    """Calcula (n, mean, M2, M3, M4) em float64 para um vetor 1D."""
    n = int(values.size)
    if n == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    mean = float(np.mean(values))
    diff = values - mean
    diff2 = diff * diff
    m2 = float(np.sum(diff2))
    m3 = float(np.sum(diff2 * diff))
    m4 = float(np.sum(diff2 * diff2))
    return n, mean, m2, m3, m4


def descriptive_prob_stats(prob_map, gt_mask=None) -> dict:
    """
    Calcula métricas descritivas sobre o mapa contínuo de probabilidades `prob_map`:
      - Média (`prob_mean`) e desvio padrão (`prob_std`)
      - Assimetria (`prob_skewness`, momento central de 3ª ordem normalizado)
      - Curtose em excesso (`prob_excess_kurtosis`, Fisher: normal = 0)
      - Entropia binária média global (`pred_entropy_mean`) e por classe real
        (`pred_entropy_road_mean`, `pred_entropy_bg_mean`) quando `gt_mask` é fornecida.
    """
    p = np.clip(np.asarray(prob_map, dtype=np.float64), 0.0, 1.0).ravel()
    n, mean, m2, m3, m4 = _central_moments_1d(p)

    var = (m2 / n) if n > 0 else 0.0
    std = float(np.sqrt(var))
    if var > 0.0:
        skewness = float((m3 / n) / (var ** 1.5))
        excess_kurtosis = float((m4 / n) / (var * var) - 3.0)
    else:
        skewness = 0.0
        excess_kurtosis = 0.0

    entropy = binary_prediction_entropy(p)
    ent_mean = float(np.mean(entropy)) if n > 0 else 0.0

    ent_road = None
    ent_bg = None
    if gt_mask is not None:
        gt_flat = (np.asarray(gt_mask) > 0).ravel()
        if gt_flat.shape != p.shape:
            raise ValueError("prob_map e gt_mask devem possuir o mesmo número de pixels.")
        if np.any(gt_flat):
            ent_road = float(np.mean(entropy[gt_flat]))
        if np.any(~gt_flat):
            ent_bg = float(np.mean(entropy[~gt_flat]))

    return {
        "prob_mean": float(mean),
        "prob_std": std,
        "prob_skewness": skewness,
        "prob_excess_kurtosis": excess_kurtosis,
        "pred_entropy_mean": ent_mean,
        "pred_entropy_road_mean": ent_road,
        "pred_entropy_bg_mean": ent_bg,
    }


class ProbMomentsAccumulator:
    """
    Acumulador incremental exato (algoritmo de Pébay) para combinar momentos
    centrais (média, variância, assimetria, curtose) e entropia média de
    `prob_map` ao longo de todas as imagens de uma partição sem armazenar
    todos os pixels em memória.
    """

    def __init__(self):
        self.n: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.m3: float = 0.0
        self.m4: float = 0.0
        self.entropy_sum: float = 0.0
        self.entropy_road_sum: float = 0.0
        self.road_count: int = 0
        self.entropy_bg_sum: float = 0.0
        self.bg_count: int = 0

    def update(self, prob_map, gt_mask=None) -> dict:
        """Atualiza o acumulador com uma imagem e retorna as métricas dessa imagem."""
        p = np.clip(np.asarray(prob_map, dtype=np.float64), 0.0, 1.0).ravel()
        n_b, mean_b, m2_b, m3_b, m4_b = _central_moments_1d(p)

        if n_b > 0:
            if self.n == 0:
                self.n = n_b
                self.mean = mean_b
                self.m2 = m2_b
                self.m3 = m3_b
                self.m4 = m4_b
            else:
                n_a = self.n
                n = n_a + n_b
                delta = mean_b - self.mean
                delta2 = delta * delta
                delta3 = delta2 * delta
                delta4 = delta2 * delta2

                self.m4 = (
                    self.m4
                    + m4_b
                    + delta4 * (n_a * n_b * (n_a * n_a - n_a * n_b + n_b * n_b) / (n * n * n))
                    + 6.0 * delta2 * ((n_a * n_a * m2_b + n_b * n_b * self.m2) / (n * n))
                    + 4.0 * delta * ((n_a * m3_b - n_b * self.m3) / n)
                )
                self.m3 = (
                    self.m3
                    + m3_b
                    + delta3 * (n_a * n_b * (n_a - n_b) / (n * n))
                    + 3.0 * delta * ((n_a * m2_b - n_b * self.m2) / n)
                )
                self.m2 = self.m2 + m2_b + delta2 * (n_a * n_b / n)
                self.mean = self.mean + delta * (n_b / n)
                self.n = n

        entropy = binary_prediction_entropy(p)
        ent_sum = float(np.sum(entropy))
        self.entropy_sum += ent_sum

        var_b = (m2_b / n_b) if n_b > 0 else 0.0
        img_stats = {
            "prob_mean": float(mean_b),
            "prob_std": float(np.sqrt(var_b)),
            "prob_skewness": float((m3_b / n_b) / (var_b ** 1.5)) if var_b > 0 else 0.0,
            "prob_excess_kurtosis": float((m4_b / n_b) / (var_b * var_b) - 3.0) if var_b > 0 else 0.0,
            "pred_entropy_mean": float(ent_sum / n_b) if n_b > 0 else 0.0,
            "pred_entropy_road_mean": None,
            "pred_entropy_bg_mean": None,
        }

        if gt_mask is not None:
            gt_flat = (np.asarray(gt_mask) > 0).ravel()
            if gt_flat.shape != p.shape:
                raise ValueError("prob_map e gt_mask devem possuir o mesmo número de pixels.")
            r_cnt = int(np.sum(gt_flat))
            b_cnt = int(gt_flat.size - r_cnt)
            if r_cnt > 0:
                r_sum = float(np.sum(entropy[gt_flat]))
                self.entropy_road_sum += r_sum
                self.road_count += r_cnt
                img_stats["pred_entropy_road_mean"] = r_sum / r_cnt
            if b_cnt > 0:
                b_sum = float(np.sum(entropy[~gt_flat]))
                self.entropy_bg_sum += b_sum
                self.bg_count += b_cnt
                img_stats["pred_entropy_bg_mean"] = b_sum / b_cnt

        return img_stats

    def finalize(self) -> dict:
        """Retorna as métricas globais consolidadas de toda a partição."""
        var = (self.m2 / self.n) if self.n > 0 else 0.0
        std = float(np.sqrt(var))
        if var > 0.0:
            skewness = float((self.m3 / self.n) / (var ** 1.5))
            excess_kurtosis = float((self.m4 / self.n) / (var * var) - 3.0)
        else:
            skewness = 0.0
            excess_kurtosis = 0.0

        return {
            "prob_mean": float(self.mean),
            "prob_std": std,
            "prob_skewness": skewness,
            "prob_excess_kurtosis": excess_kurtosis,
            "pred_entropy_mean": float(self.entropy_sum / self.n) if self.n > 0 else 0.0,
            "pred_entropy_road_mean": (
                float(self.entropy_road_sum / self.road_count) if self.road_count > 0 else None
            ),
            "pred_entropy_bg_mean": (
                float(self.entropy_bg_sum / self.bg_count) if self.bg_count > 0 else None
            ),
        }