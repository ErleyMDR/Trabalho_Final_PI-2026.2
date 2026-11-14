import numpy as np

# Conversão para escala de cinza, otimizada. key deve aceitar numpy.ndarray como parametro
def convert_2_gray(img, *, key=np.mean):
    img = np.asarray(img)

    if img.ndim == 2:
        return img.copy()

    gray = key(img, axis=2)

    return np.clip(gray, 0, 255).astype(np.uint8)


def normalize_for_display(img):
    """
    Normalização exclusiva para visualização.
    Não utilizar antes de calcular Fisher ou Otsu.
    """
    img = np.asarray(img, dtype=np.float64)

    if img.size == 0:
        raise ValueError("Imagem vazia.")

    mn = np.min(img)
    mx = np.max(img)

    if mx == mn:
        return np.zeros(img.shape, dtype=np.uint8)

    normalized = (img - mn) / (mx - mn)

    return np.clip(normalized * 255, 0, 255).astype(np.uint8)