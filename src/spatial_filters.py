import numpy as np
import math

def sobel_features(img):
    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 2:
        raise ValueError("A imagem deve estar em escala de cinza.")

    # Aplica padding zero de 1 pixel à imagem.
    padded = np.pad(
        img,
        pad_width=1,
        mode="constant"
    )

    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, e, f = padded[1:-1, :-2], padded[1:-1, 1:-1], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]

    gx = -a + c - 2*d + 2*f - g + i
    gy = -a - 2*b - c + g + 2*h + i

    magnitude = np.sqrt(gx**2 + gy**2)

    return gx, gy, magnitude

def sobel_magnitude(img):
    _, _, magnitude = sobel_features(img)
    return magnitude


# ============================================================
#  LAPLACIANO MANUAL
# ============================================================

def laplacian_filter(
        img,
        *,
        neighborhood=8,
        padding="constant"
):
    """
    Aplica o operador Laplaciano manualmente.

    neighborhood:
        4 -> vizinhança de quatro pixels.
        8 -> vizinhança de oito pixels.
    """
    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 2:
        raise ValueError("A imagem deve ser 2D.")

    if neighborhood not in (4, 8):
        raise ValueError("neighborhood deve ser 4 ou 8.")

    padded = np.pad(
        img,
        pad_width=1,
        mode=padding
    )

    a = padded[:-2, :-2]
    b = padded[:-2, 1:-1]
    c = padded[:-2, 2:]

    d = padded[1:-1, :-2]
    e = padded[1:-1, 1:-1]
    f = padded[1:-1, 2:]

    g = padded[2:, :-2]
    h = padded[2:, 1:-1]
    i = padded[2:, 2:]

    if neighborhood == 4:
        return b + d + f + h - 4 * e

    return a + b + c + d + f + g + h + i - 8 * e

# ============================================================
# HIGH BOOST LAPLACIANO MANUAL
# ============================================================

def laplacian_high_boost(img, *, alpha=1.0, neighborhood=4, padding="constant"):
    img = np.asarray(img, dtype=np.float64)

    laplacian = laplacian_filter(
        img,
        neighborhood=neighborhood,
        padding=padding
    )

    return img - alpha * laplacian

# ============================================================
#  SUAVIZAÇÃO GAUSSIANA UNIDIMENSIONAL
# ============================================================

def gaussian_kernel_1d(sigma):
    """
    Gera um kernel Gaussiano unidimensional.

    O raio é definido como ceil(3 * sigma).
    """
    if sigma <= 0:
        raise ValueError("Sigma deve ser positivo.")

    radius = math.ceil(3 * sigma)

    x = np.arange(
        -radius,
        radius + 1,
        dtype=np.float64
    )

    kernel = np.exp(
        -(x**2) / (2 * sigma**2)
    )

    kernel /= kernel.sum()

    return kernel


# ============================================================
#  SUAVIZAÇÃO GAUSSIANA MANUAL
# ============================================================

def gaussian_blur_manual(img, *, sigma):
    """
    Aplica suavização Gaussiana utilizando separabilidade.

    A operação é realizada em duas etapas:
        1. Convolução horizontal.
        2. Convolução vertical.

    Utiliza padding reflect para tratar as bordas.
    """
    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 2:
        raise ValueError("A imagem deve ser 2D.")

    kernel = gaussian_kernel_1d(sigma)

    radius = len(kernel) // 2

    height, width = img.shape

    # --------------------------------------------------------
    # Convolução horizontal
    # --------------------------------------------------------

    padded = np.pad(
        img,
        ((0, 0), (radius, radius)),
        mode="reflect"
    )

    horizontal = np.zeros_like(img)

    for i, weight in enumerate(kernel):

        horizontal += weight * padded[
            :,
            i:i + width
        ]

    # --------------------------------------------------------
    # Convolução vertical
    # --------------------------------------------------------

    padded = np.pad(
        horizontal,
        ((radius, radius), (0, 0)),
        mode="reflect"
    )

    result = np.zeros_like(img)

    for i, weight in enumerate(kernel):

        result += weight * padded[
            i:i + height,
            :
        ]

    return result

# ============================================================
#  GAUSSIANO-LAPLACIANO (LoG)
# ============================================================

def gaussian_laplacian_filter(img, *, sigma=1.4):
    """
    Aplica o filtro Gaussiano-Laplaciano.

    1. Suavização Gaussiana.
    2. Aplicação do Laplaciano de oito vizinhos.
    """
    blurred = gaussian_blur_manual(
        img,
        sigma=sigma
    )

    return laplacian_filter(
        blurred,
        neighborhood=8,
        padding="constant"
    )


# ============================================================
#  FILTRO BILATERAL
# ============================================================

def bilateral_filter_color(
        img,
        *,
        sigma_space=2.0,
        sigma_color=25.0,
        radius=None,
        padding="reflect"
):
    """
    Aplica filtro bilateral em uma imagem BGR.

    A distância de intensidade considera conjuntamente
    os três canais de cor.
    """

    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 3 or img.shape[2] != 3:

        raise ValueError(
            "A imagem deve possuir três canais BGR."
        )

    if sigma_space <= 0 or sigma_color <= 0:

        raise ValueError(
            "Os parâmetros sigma devem ser positivos."
        )

    if radius is None:

        radius = int(np.ceil(2 * sigma_space))

    if radius < 1:

        raise ValueError(
            "radius deve ser maior ou igual a 1."
        )

    height, width, _ = img.shape

    padded = np.pad(
        img,
        pad_width=((radius, radius), (radius, radius), (0, 0)),
        mode=padding
    )

    center = padded[
        radius:radius + height,
        radius:radius + width,
        :
    ]

    weighted_sum = np.zeros_like(center)
    weight_sum = np.zeros((height, width, 1), dtype=np.float64)

    spatial_denominator = 2 * sigma_space**2
    color_denominator = 2 * sigma_color**2

    for dy in range(-radius, radius + 1):

        for dx in range(-radius, radius + 1):

            distance_squared = dx**2 + dy**2

            spatial_weight = np.exp(
                -distance_squared / spatial_denominator
            )

            neighbor = padded[
                radius + dy:radius + dy + height,
                radius + dx:radius + dx + width,
                :
            ]

            color_distance_squared = np.sum(
                (center - neighbor)**2,
                axis=2,
                keepdims=True
            )

            range_weight = np.exp(
                -color_distance_squared / color_denominator
            )

            weight = spatial_weight * range_weight

            weighted_sum += neighbor * weight
            weight_sum += weight

    result = weighted_sum / weight_sum

    return result.astype(np.float32)

# ============================================================
#  FILTRO BILATERAL
# ============================================================

def bilateral_filter(
        img,
        *,
        sigma_space=2.0,
        sigma_color=25.0,
        radius=None,
        padding="reflect"
):
    """
    Aplica o filtro bilateral manualmente em uma imagem grayscale.

    Parameters
    ----------
    img : np.ndarray
        Imagem em escala de cinza.

    sigma_space : float
        Desvio padrão espacial.

    sigma_color : float
        Desvio padrão da diferença de intensidade.

    radius : int | None
        Raio da vizinhança. Caso None, utiliza ceil(2 * sigma_space).

    padding : str
        Modo de padding utilizado pelo np.pad.

    Returns
    -------
    np.ndarray
        Imagem filtrada em float32.
    """

    img = np.asarray(img, dtype=np.float64)

    if img.ndim != 2:
        raise ValueError(
            "A imagem deve estar em escala de cinza."
        )

    if sigma_space <= 0:
        raise ValueError("sigma_space deve ser positivo.")

    if sigma_color <= 0:
        raise ValueError("sigma_color deve ser positivo.")

    if radius is None:
        radius = int(np.ceil(2 * sigma_space))

    if radius < 1:
        raise ValueError("radius deve ser maior ou igual a 1.")

    height, width = img.shape

    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

    padded = np.pad(
        img,
        pad_width=radius,
        mode=padding
    )

    # Região central da imagem.
    center = padded[
        radius:radius + height,
        radius:radius + width
    ]

    # Acumuladores da soma ponderada.
    weighted_sum = np.zeros_like(center)
    weight_sum = np.zeros_like(center)

    # --------------------------------------------------------
    # Parâmetros dos pesos gaussianos
    # --------------------------------------------------------

    spatial_denominator = 2 * sigma_space**2
    color_denominator = 2 * sigma_color**2

    # --------------------------------------------------------
    # Percorre a vizinhança espacial
    # --------------------------------------------------------

    for dy in range(-radius, radius + 1):

        for dx in range(-radius, radius + 1):

            # Distância espacial ao quadrado.
            distance_squared = dx**2 + dy**2

            # Peso espacial.
            spatial_weight = np.exp(
                -distance_squared / spatial_denominator
            )

            # Região deslocada.
            neighbor = padded[
                radius + dy:radius + dy + height,
                radius + dx:radius + dx + width
            ]

            # Diferença de intensidade.
            intensity_difference = center - neighbor

            # Peso de intensidade.
            range_weight = np.exp(
                -(intensity_difference**2) / color_denominator
            )

            # Peso bilateral.
            weight = spatial_weight * range_weight

            # Acumulação ponderada.
            weighted_sum += neighbor * weight
            weight_sum += weight

    # --------------------------------------------------------
    # Normalização
    # --------------------------------------------------------

    result = weighted_sum / weight_sum

    return result.astype(np.float32)