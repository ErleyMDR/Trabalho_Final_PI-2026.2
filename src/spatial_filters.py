import numpy as np
import math

def sobel_magnitude(img):
    img = np.asarray(img, dtype=np.float64)

    padded = np.pad(img, pad_width=1, mode="constant")

    a, b, c = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
    d, e, f = padded[1:-1, :-2], padded[1:-1, 1:-1], padded[1:-1, 2:]
    g, h, i = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]

    gx = -a + c - 2*d + 2*f - g + i
    gy = -a - 2*b - c + g + 2*h + i

    return np.sqrt(gx**2 + gy**2)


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