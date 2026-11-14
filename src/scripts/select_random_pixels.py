import numpy as np


def sample_pixels(
        features,
        mask,
        *,
        n_road=200,
        n_background=600,
        rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    if features.shape[:2] != mask.shape[:2]:
        raise ValueError("Dimensões incompatíveis entre features e máscara.")

    x = features.reshape(-1, features.shape[-1])
    y = (mask > 0).astype(np.uint8).reshape(-1)

    road_idx = np.flatnonzero(y == 1)
    background_idx = np.flatnonzero(y == 0)

    n_road = min(n_road, len(road_idx))
    n_background = min(n_background, len(background_idx))

    selected_road = rng.choice(
        road_idx,
        size=n_road,
        replace=False
    )

    selected_background = rng.choice(
        background_idx,
        size=n_background,
        replace=False
    )

    selected = np.concatenate([
        selected_road,
        selected_background
    ])

    rng.shuffle(selected)

    return x[selected], y[selected]