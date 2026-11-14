import pandas as pd
import random
import os

from pathlib import Path
from typing import Literal

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

DATASET_FOLDER = os.path.dirname(os.path.realpath(__file__)) + "/massachusetts-roads-dataset"
IMAGES_FOLDER = "massachusetts-roads-dataset/tiff"

def download_dataset():
    import kagglehub

    # Download latest version
    path = kagglehub.dataset_download("balraj98/massachusetts-roads-dataset", output_dir=DATASET_FOLDER)

    print("Path to dataset files:", path)
    return path


def load_dataset(
        dataset_path: str,
        *,
        split: Literal["test", "train", "val"]
):
    dataset_path = Path(dataset_path)

    metadata_path = dataset_path / "metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Arquivo metadata.csv não encontrado: {metadata_path}"
        )

    metadata = pd.read_csv(metadata_path)

    # Filtra somente as imagens pertencentes à partição solicitada.
    metadata = metadata[metadata["split"] == split]

    image_paths = []
    label_paths = []

    for _, row in metadata.iterrows():

        image_path = dataset_path / row["tiff_image_path"]
        label_path = dataset_path / row["tif_label_path"]

        # Verifica se os arquivos possuem extensões suportadas.
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Verifica a existência dos arquivos.
        if not image_path.is_file() or not label_path.is_file():
            continue

        image_paths.append(str(image_path))
        label_paths.append(str(label_path))

    return image_paths, label_paths

# Método utilitário, carrega imagens aleatórias do dataset com limite de amostragem definido pelo parametro amount
def load_dataset_random(
        dataset_path: str,
        *,
        split: Literal["test", "train", "val"],
        amount: int
):
    if amount < 0:
        raise ValueError("O tamanho da amostragem não pode ser negativo.")

    image_paths, label_paths = load_dataset(
        dataset_path,
        split=split
    )

    # Seleciona aleatoriamente até o limite solicitado.
    indices = random.sample(
        range(len(image_paths)),
        min(amount, len(image_paths))
    )

    sampled_images = [image_paths[i] for i in indices]
    sampled_labels = [label_paths[i] for i in indices]

    return sampled_images, sampled_labels

if __name__ == '__main__':
    download_dataset()