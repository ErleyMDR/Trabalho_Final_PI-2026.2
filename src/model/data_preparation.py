import hashlib
import os
import numpy as np
import cv2
from typing import Literal
from pathlib import Path
from dataset.dataset import (
    __file__ as datasetfile,
    load_dataset
)


OUTPUT_FOLDER = Path(os.path.dirname(os.path.realpath(datasetfile)) + "/output")

SPLITS = ("train", "test", "val")

# ============================================================
# CAMINHOS DOS PRÉ-PROCESSAMENTOS
# ============================================================

SOBEL_PATH = OUTPUT_FOLDER / "Sobel"

LOG_08_PATH = OUTPUT_FOLDER / "LoG0_8"

LOG_10_PATH = OUTPUT_FOLDER / "LoG1_0"

BILATERAL_PATH = OUTPUT_FOLDER / "Bilateral_d1_0_r20"


PREPROCESSED_PATHS = {
    "sobel": SOBEL_PATH,
    "log_0.8": LOG_08_PATH,
    "log_1.0": LOG_10_PATH,
    "bilateral": BILATERAL_PATH
}


def resolve_preprocessed_paths(
        output_folder: str | Path | None = None,
        *,
        bilateral_dirname: str = "Bilateral_d1_0_r20"
) -> dict[str, Path]:
    """
    Resolve os diretórios de pré-processamento a partir de uma pasta raiz `output/`.
    Quando `output_folder` é None, utiliza o `OUTPUT_FOLDER` padrão do repositório.
    """
    root = Path(output_folder) if output_folder is not None else OUTPUT_FOLDER
    return {
        "sobel": root / "Sobel",
        "log_0.8": root / "LoG0_8",
        "log_1.0": root / "LoG1_0",
        "bilateral": root / bilateral_dirname,
    }


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """
    Carrega uma imagem em formato BGR (H, W, 3) float32 preservando a convenção
    do OpenCV utilizada em todo o projeto.
    """
    image_path = Path(image_path)
    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    if img_bgr is None:
        raise ValueError(f"Não foi possível carregar a imagem: {image_path}")

    if img_bgr.ndim == 2:
        img_bgr = np.repeat(img_bgr[..., np.newaxis], 3, axis=2)
    elif img_bgr.ndim == 3:
        if img_bgr.shape[2] == 4:
            img_bgr = img_bgr[:, :, :3]
        elif img_bgr.shape[2] != 3:
            raise ValueError(f"Número de canais não suportado: {img_bgr.shape}")
    else:
        raise ValueError(f"Formato de imagem não suportado: {img_bgr.shape}")

    return img_bgr.astype(np.float32)


def load_binary_mask(label_path: str | Path) -> np.ndarray:
    """
    Carrega uma máscara de segmentação e retorna matriz binária (H, W) uint8
    com 1 para estrada e 0 para fundo.
    """
    label_path = Path(label_path)
    mask_raw = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)

    if mask_raw is None:
        raise ValueError(f"Não foi possível carregar a máscara: {label_path}")

    if mask_raw.ndim == 3:
        if mask_raw.shape[2] == 4:
            mask_bgr = mask_raw[:, :, :3]
        elif mask_raw.shape[2] == 3:
            mask_bgr = mask_raw
        else:
            raise ValueError(
                f"Número de canais inválido na máscara: {mask_raw.shape}"
            )

        mask_bgr = mask_bgr.astype(np.float32)
        mask_raw = (
            0.114 * mask_bgr[:, :, 0]
            + 0.587 * mask_bgr[:, :, 1]
            + 0.299 * mask_bgr[:, :, 2]
        )
    elif mask_raw.ndim != 2:
        raise ValueError(f"Formato inválido da máscara: {mask_raw.shape}")

    return (mask_raw > 0).astype(np.uint8)


def load_image_preprocessed_dict(
        preprocessed_index_map: dict[str, dict[str, Path]],
        image_path: str | Path
) -> dict[str, dict[str, object]]:
    """
    Carrega sob demanda os arquivos pré-processados necessários para uma única
    imagem no formato esperado por `build_pixel_features()`.
    """
    image_path = Path(image_path)
    image_preprocessed = {}

    for name, preprocessed_index in preprocessed_index_map.items():
        file_path = get_preprocessed_file(preprocessed_index, image_path)
        image_preprocessed[name] = {
            image_path.stem: load_preprocessed_file(file_path)
        }

    return image_preprocessed

# ============================================================
# CONFIGURAÇÃO DOS EXPERIMENTOS
# ============================================================

RF_EXPERIMENTS = {

    # Imagem original
    "E1": {
        "base": "original",
        "features": ()
    },

    "E2": {
        "base": "original",
        "features": ("sobel",)
    },

    "E3": {
        "base": "original",
        "features": ("log_0.8",)
    },

    "E4": {
        "base": "original",
        "features": ("log_1.0",)
    },

    "E5": {
        "base": "original",
        "features": ("log_0.8", "log_1.0")
    },

    # Imagem bilateral
    "E6": {
        "base": "bilateral",
        "features": ()
    },

    "E7": {
        "base": "bilateral",
        "features": ("sobel",)
    },

    "E8": {
        "base": "bilateral",
        "features": ("log_0.8",)
    },

    "E9": {
        "base": "bilateral",
        "features": ("log_1.0",)
    },

    "E10": {
        "base": "bilateral",
        "features": ("log_0.8", "log_1.0")
    }

}


def sample_pixels(
        mask,
        *,
        n_road=200,
        n_background=600,
        rng=None
):
    """
    Seleciona pixels de estrada e fundo sem reposição.

    Parameters
    ----------
    mask : np.ndarray
        Máscara binária com shape (H, W).

    n_road : int
        Quantidade máxima de pixels de estrada.

    n_background : int
        Quantidade máxima de pixels de fundo.

    rng : np.random.Generator | None
        Gerador aleatório.

    Returns
    -------
    selected : np.ndarray
        Índices lineares dos pixels selecionados.

    y : np.ndarray
        Classes correspondentes (N,), dtype uint8.
    """

    if rng is None:
        rng = np.random.default_rng()

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError(
            f"A máscara deve possuir duas dimensões. "
            f"Formato recebido: {mask.shape}"
        )

    if n_road < 0 or n_background < 0:
        raise ValueError(
            "As quantidades de amostras não podem ser negativas."
        )

    mask_flat = mask.reshape(-1)

    # --------------------------------------------------------
    # Identificação das classes
    # --------------------------------------------------------

    road_idx = np.flatnonzero(mask_flat > 0)
    background_idx = np.flatnonzero(mask_flat == 0)

    # --------------------------------------------------------
    # Quantidade de amostras
    # --------------------------------------------------------

    n_road = min(n_road, len(road_idx))
    n_background = min(n_background, len(background_idx))

    # --------------------------------------------------------
    # Amostragem
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Rótulos correspondentes
    # --------------------------------------------------------

    y = (mask_flat[selected] > 0).astype(np.uint8)

    return selected, y


def index_preprocessed_dataset(
        preprocessed_path: str | Path,
        *,
        split: Literal["train", "test", "val"]
):
    """
    Indexa os caminhos dos arquivos pré-processados,
    sem carregar seus conteúdos na memória.

    Returns
    -------
    dict
        {
            "nome_da_imagem": Path,
            ...
        }
    """

    preprocessed_path = Path(preprocessed_path)

    split_path = preprocessed_path / split

    if not split_path.is_dir():

        raise FileNotFoundError(
            f"Partição não encontrada: {split_path}"
        )

    files = sorted(
        path
        for path in split_path.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".npy", ".npz"}
    )

    results = {}

    for file_path in files:

        image_key = (
            file_path
            .relative_to(split_path)
            .with_suffix("")
            .as_posix()
        )

        if image_key in results:

            raise ValueError(
                f"Arquivo duplicado na partição {split}: "
                f"{image_key}"
            )

        results[image_key] = file_path

    return results


def load_preprocessed_file(file_path: str | Path):
    """
    Carrega um único arquivo pré-processado.

    .npy:
        Retorna um ndarray.

    .npz:
        Retorna um dicionário de ndarrays.
    """

    file_path = Path(file_path)

    if file_path.suffix.lower() == ".npy":

        return np.load(
            file_path,
            mmap_mode="r",
            allow_pickle=False
        )

    if file_path.suffix.lower() == ".npz":

        with np.load(
                file_path,
                allow_pickle=False
        ) as archive:

            return {
                key: archive[key]
                for key in archive.files
            }

    raise ValueError(
        f"Formato não suportado: {file_path.suffix}"
    )

"""
    Exemplos de uso para load_preprocessed_dataset():
    LoG:
        Carregar uma partição específica
        Por exemplo, para carregar as respostas LoG com sigma 0.8 da partição de treinamento:
        
        log_features = load_preprocessed_dataset(
            LOG_08_PATH,
            split="train"
        )
    
        Consultar uma imagem:
            log_img = log_features["17578855_15"]
            
            print(log_img.shape)
            print(log_img.dtype)
            print(log_img.min())
            print(log_img.max())
            
        O resultado será um array bidimensional float32, preservando as respostas assinadas da LoG.
        
    Sobel:
        Carregar:
            sobel_features = load_preprocessed_dataset(
                SOBEL_PATH,
                split="train"
            )
        
        Como os arquivos Sobel são .npz, cada imagem terá um dicionário:
            sobel_img = sobel_features["17578855_15"]
            
            gx = sobel_img["gx"]
            gy = sobel_img["gy"]
            magnitude = sobel_img["magnitude"]
            
            print(gx.shape)
            print(gy.shape)
            print(magnitude.shape)
            
    Acessar apenas uma imagem:
        log_dataset = load_preprocessed_dataset(LOG_08_PATH)
        log_img = log_dataset["train"]["17578855_15"]
        
    Ou, se quiser carregar todos os pré-processamentos de uma vez:
        preprocessed_data = {
            name: load_preprocessed_dataset(
                path,
                split="train"
            )
        
            for name, path in PREPROCESSED_PATHS.items()
        
        }
"""

def load_preprocessed_dataset(
        preprocessed_path: str | Path,
        *,
        split: Literal["train", "test", "val"] | None = None
):
    """
    Carrega imagens pré-processadas armazenadas em arquivos .npy ou .npz.

    Parameters
    ----------
    preprocessed_path : str | Path
        Diretório raiz contendo as partições pré-processadas.

        Exemplo:
            OUTPUT_FOLDER / "LoG0_8"

    split : Literal["train", "test", "val"] | None
        Partição desejada.

        Se None, carrega todas as partições disponíveis.

    Returns
    -------
    dict
        Quando split é especificado:

            {
                "nome_da_imagem": np.ndarray,
                ...
            }

        Quando split é None:

            {
                "train": {
                    "nome_da_imagem": np.ndarray,
                    ...
                },
                "test": {...},
                "val": {...}
            }

        Arquivos .npy retornam um array NumPy.

        Arquivos .npz retornam um dicionário de arrays NumPy.
        Exemplo:
            {
                "gx": np.ndarray,
                "gy": np.ndarray,
                "magnitude": np.ndarray
            }
    """

    preprocessed_path = Path(preprocessed_path)

    if not preprocessed_path.is_dir():

        raise FileNotFoundError(
            f"Diretório não encontrado: {preprocessed_path}"
        )

    if split is not None and split not in SPLITS:

        raise ValueError(
            f"Partição inválida: {split}. "
            f"Utilize uma das opções: {SPLITS}"
        )

    selected_splits = (
        [split]
        if split is not None
        else SPLITS
    )

    results = {}

    # --------------------------------------------------------
    # Carregamento das partições
    # --------------------------------------------------------

    for current_split in selected_splits:

        split_path = preprocessed_path / current_split

        if not split_path.is_dir():

            if split is not None:

                raise FileNotFoundError(
                    f"Partição não encontrada: {split_path}"
                )

            continue

        split_results = {}

        # ----------------------------------------------------
        # Localização dos arquivos
        # ----------------------------------------------------

        files = sorted(
            path
            for path in split_path.rglob("*")
            if path.is_file() and path.suffix.lower() in {".npy", ".npz"}
        )

        # ----------------------------------------------------
        # Carregamento dos arquivos
        # ----------------------------------------------------

        for file_path in files:

            # Caminho relativo sem extensão.
            # Permite identificar imagens em subdiretórios.
            image_key = file_path.relative_to(split_path).with_suffix("")

            image_key = image_key.as_posix()

            if image_key in split_results:

                raise ValueError(
                    f"Arquivo duplicado na partição {current_split}: "
                    f"{image_key}"
                )

            data = None
            if file_path.suffix.lower() == ".npy":

                data = np.load(
                    file_path,
                    allow_pickle=False
                )

            else:

                with np.load(
                        file_path,
                        allow_pickle=False
                ) as archive:

                    data = {
                        key: archive[key].copy()
                        for key in archive.files
                    }

            split_results[image_key] = data

        results[current_split] = split_results

    # --------------------------------------------------------
    # Resultado
    # --------------------------------------------------------

    if split is not None:

        return results.get(split, {})

    return results


def get_preprocessed_features(
        preprocessed_data,
        image_path
):
    """
    Recupera as características pré-processadas de uma imagem.

    preprocessed_data:
        Dicionário retornado por load_preprocessed_dataset().

    image_path:
        Caminho da imagem original.
    """

    image_path = Path(image_path)

    image_key = image_path.stem

    if image_key in preprocessed_data:

        return preprocessed_data[image_key]

    # Procura correspondência pelo nome do arquivo.
    matches = [
        value
        for key, value in preprocessed_data.items()
        if Path(key).stem == image_key
    ]

    if len(matches) == 0:

        raise KeyError(
            f"Características não encontradas para: {image_key}"
        )

    if len(matches) > 1:

        raise ValueError(
            f"Mais de uma correspondência encontrada para: {image_key}"
        )

    return matches[0]


def get_preprocessed_file(
        preprocessed_index,
        image_path
):
    """
    Localiza o arquivo pré-processado correspondente
    a uma imagem original.
    """

    image_path = Path(image_path)

    image_key = image_path.stem

    if image_key in preprocessed_index:

        return preprocessed_index[image_key]

    matches = [
        file_path
        for key, file_path in preprocessed_index.items()
        if Path(key).stem == image_key
    ]

    if len(matches) == 0:

        raise KeyError(
            f"Arquivo pré-processado não encontrado: {image_key}"
        )

    if len(matches) > 1:

        raise ValueError(
            f"Mais de uma correspondência encontrada: {image_key}"
        )

    return matches[0]


def build_pixel_features(
        img_bgr,
        *,
        pixel_indices,
        experiment,
        preprocessed_data,
        image_path
):
    """
    Constrói os vetores de características somente para
    os pixels selecionados.

    Parameters
    ----------
    img_bgr : np.ndarray
        Imagem original BGR, com shape (H, W, 3).

    pixel_indices : np.ndarray
        Índices lineares dos pixels selecionados.

    experiment : str
        Identificador do experimento (E1 até E10).

    preprocessed_data : dict
        Dicionário contendo os resultados pré-processados.

    image_path : str | Path
        Caminho da imagem original.

    Returns
    -------
    np.ndarray
        Matriz de características com shape (N, C),
        dtype float32.
    """

    if experiment not in RF_EXPERIMENTS:

        raise ValueError(
            f"Experimento desconhecido: {experiment}"
        )

    config = RF_EXPERIMENTS[experiment]

    base_type = config["base"]
    additional_features = config["features"]

    img_bgr = np.asarray(img_bgr)

    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:

        raise ValueError(
            "A imagem original deve possuir formato BGR (H, W, 3)."
        )

    height, width, _ = img_bgr.shape

    # --------------------------------------------------------
    # Índices dos pixels
    # --------------------------------------------------------

    pixel_indices = np.asarray(
        pixel_indices,
        dtype=np.intp
    )

    if pixel_indices.ndim != 1:

        raise ValueError(
            "pixel_indices deve possuir uma dimensão."
        )

    if np.any(pixel_indices < 0) or np.any(
            pixel_indices >= height * width
    ):

        raise ValueError(
            "Existem índices de pixels fora dos limites da imagem."
        )

    n_samples = len(pixel_indices)

    feature_maps = []

    # --------------------------------------------------------
    # Imagem-base
    # --------------------------------------------------------

    if base_type == "original":

        # Extrai somente os pixels selecionados.
        base_features = img_bgr.reshape(-1, 3)[pixel_indices]

        feature_maps.append(
            np.asarray(
                base_features,
                dtype=np.float32
            )
        )

    elif base_type == "bilateral":

        if "bilateral" not in preprocessed_data:

            raise KeyError(
                "O experimento requer o pré-processamento "
                "'bilateral'."
            )

        base_features = get_preprocessed_features(
            preprocessed_data["bilateral"],
            image_path
        )

        # ----------------------------------------------------
        # Bilateral armazenado em .npz
        # ----------------------------------------------------

        if isinstance(base_features, dict):

            required_channels = ("B", "G", "R")

            if not all(
                    channel in base_features
                    for channel in required_channels
            ):

                raise ValueError(
                    "O arquivo bilateral BGR deve possuir "
                    "as chaves B, G e R."
                )

            channels = []

            for channel in required_channels:

                channel_data = base_features[channel]

                if channel_data.shape != (height, width):

                    raise ValueError(
                        f"Dimensões incompatíveis no canal "
                        f"{channel}: {channel_data.shape}"
                    )

                channels.append(
                    np.asarray(
                        channel_data.reshape(-1)[pixel_indices],
                        dtype=np.float32
                    )
                )

            base_features = np.column_stack(channels)

        # ----------------------------------------------------
        # Bilateral armazenado em .npy
        # ----------------------------------------------------

        else:

            base_features = np.asarray(base_features)

            if (
                    base_features.ndim != 3
                    or base_features.shape != (height, width, 3)
            ):

                raise ValueError(
                    "A imagem bilateral deve possuir três canais "
                    f"BGR. Formato recebido: {base_features.shape}"
                )

            base_features = base_features.reshape(-1, 3)[pixel_indices]

            base_features = np.asarray(
                base_features,
                dtype=np.float32
            )

        feature_maps.append(base_features)

    else:

        raise ValueError(
            f"Tipo de imagem-base desconhecido: {base_type}"
        )

    # --------------------------------------------------------
    # Características adicionais
    # --------------------------------------------------------

    for feature_name in additional_features:

        if feature_name not in preprocessed_data:

            raise KeyError(
                f"Pré-processamento não carregado: {feature_name}"
            )

        processed = get_preprocessed_features(
            preprocessed_data[feature_name],
            image_path
        )

        # ----------------------------------------------------
        # Sobel
        # ----------------------------------------------------

        if feature_name == "sobel":

            if not isinstance(processed, dict):

                raise TypeError(
                    "As características Sobel devem estar "
                    "armazenadas em um arquivo .npz."
                )

            required = ("gx", "gy", "magnitude")

            if not all(key in processed for key in required):

                raise ValueError(
                    "Arquivo Sobel incompleto. "
                    "Esperado: gx, gy e magnitude."
                )

            for key in required:

                sobel_map = processed[key]

                if sobel_map.shape != (height, width):

                    raise ValueError(
                        f"Dimensões incompatíveis no Sobel ({key}): "
                        f"{sobel_map.shape}"
                    )

                # Extrai somente os valores selecionados.
                sampled = sobel_map.reshape(-1)[pixel_indices]

                feature_maps.append(
                    np.asarray(
                        sampled,
                        dtype=np.float32
                    ).reshape(n_samples, 1)
                )

        # ----------------------------------------------------
        # LoG
        # ----------------------------------------------------

        elif feature_name in ("log_0.8", "log_1.0"):

            if isinstance(processed, dict):

                raise TypeError(
                    f"{feature_name} deve ser um array .npy."
                )

            if processed.shape != (height, width):

                raise ValueError(
                    f"Dimensões incompatíveis em {feature_name}: "
                    f"{processed.shape}"
                )

            sampled = processed.reshape(-1)[pixel_indices]

            feature_maps.append(
                np.asarray(
                    sampled,
                    dtype=np.float32
                ).reshape(n_samples, 1)
            )

        else:

            raise ValueError(
                f"Característica não implementada: {feature_name}"
            )

    # --------------------------------------------------------
    # Concatenação das características amostradas
    # --------------------------------------------------------

    features = np.concatenate(
        feature_maps,
        axis=1
    ).astype(np.float32, copy=False)

    if not np.isfinite(features).all():

        raise ValueError(
            f"Características contêm NaN ou infinito: {image_path}"
        )

    return features


def load_experiment_preprocessed(
        experiment,
        *,
        split,
        preprocessed_paths: dict[str, Path | str] | None = None
):
    """
    Indexa somente os pré-processamentos necessários
    para determinado experimento.

    Não carrega os arrays na memória.
    """

    if experiment not in RF_EXPERIMENTS:

        raise ValueError(
            f"Experimento desconhecido: {experiment}"
        )

    paths_map = PREPROCESSED_PATHS if preprocessed_paths is None else preprocessed_paths
    config = RF_EXPERIMENTS[experiment]

    required = set(config["features"])

    if config["base"] == "bilateral":

        required.add("bilateral")

    preprocessed_data = {}

    for name in required:

        if name not in paths_map:

            raise KeyError(
                f"Caminho não configurado para: {name}"
            )

        preprocessed_data[name] = index_preprocessed_dataset(
            paths_map[name],
            split=split
        )

    return preprocessed_data


def _derive_image_seed(image_id: str, random_state: int) -> int:
    """
    Deriva uma semente determinística independente por imagem a partir de
    `(random_state, image_id)`. Garante que a amostragem de uma imagem não
    dependa da ordem de listagem em `metadata.csv` nem da presença de outras
    imagens na partição.
    """
    digest = hashlib.blake2b(
        f"{int(random_state)}:{image_id}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def build_sampling_manifest(
        dataset_path,
        *,
        split: Literal["train", "test", "val"],
        n_road: int = 200,
        n_background: int = 600,
        random_state: int = 42,
        verbose: bool = False
) -> dict[str, dict]:
    """
    Executa `sample_pixels()` uma única vez por imagem da partição (lendo apenas
    as máscaras binárias, sem carregar imagens originais ou pré-processamentos)
    e constrói um manifesto de amostragem compartilhado entre todos os
    experimentos (E1–E10).

    Returns
    -------
    dict[str, dict]
        {
            "<image_id>": {
                "pixel_indices": np.ndarray (N_i,) int64,
                "labels": np.ndarray (N_i,) uint8,
                "shape": (H, W)
            },
            ...
        }
    """
    image_paths, label_paths = load_dataset(str(dataset_path), split=split)
    if not image_paths:
        raise ValueError(f"Nenhuma imagem encontrada na partição '{split}'.")

    manifest: dict[str, dict] = {}
    total_road = 0
    total_bg = 0

    for image_path, label_path in zip(image_paths, label_paths):
        stem = Path(image_path).stem
        if stem in manifest:
            raise ValueError(f"Identificador de imagem duplicado na partição '{split}': {stem}")

        mask = load_binary_mask(label_path)
        img_rng = np.random.default_rng(_derive_image_seed(stem, random_state))
        pixel_indices, labels = sample_pixels(
            mask,
            n_road=n_road,
            n_background=n_background,
            rng=img_rng,
        )

        manifest[stem] = {
            "pixel_indices": np.asarray(pixel_indices, dtype=np.int64),
            "labels": np.asarray(labels, dtype=np.uint8),
            "shape": (int(mask.shape[0]), int(mask.shape[1])),
        }
        total_road += int(np.sum(labels == 1))
        total_bg += int(np.sum(labels == 0))
        del mask

    if verbose:
        print(
            f"[MANIFEST] split={split} | imagens={len(manifest)} | "
            f"road={total_road} | bg={total_bg} | total={total_road + total_bg}"
        )

    return manifest


def save_sampling_manifest(manifest: dict[str, dict], filepath: str | Path) -> Path:
    """
    Salva o manifesto de amostragem em `.npz` comprimido (sem pickle),
    portável entre diferentes ambientes e versões do NumPy.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    image_ids = list(manifest.keys())
    offsets = np.zeros(len(image_ids) + 1, dtype=np.int64)
    shapes = np.zeros((len(image_ids), 2), dtype=np.int32)
    idx_chunks = []
    lbl_chunks = []

    cursor = 0
    for i, img_id in enumerate(image_ids):
        entry = manifest[img_id]
        pix = np.asarray(entry["pixel_indices"], dtype=np.int64)
        lbl = np.asarray(entry["labels"], dtype=np.uint8)
        if pix.shape != lbl.shape:
            raise ValueError(f"Manifesto inconsistente em '{img_id}': {pix.shape} vs {lbl.shape}")
        idx_chunks.append(pix)
        lbl_chunks.append(lbl)
        if "shape" in entry and entry["shape"] is not None:
            shapes[i] = (int(entry["shape"][0]), int(entry["shape"][1]))
        cursor += len(pix)
        offsets[i + 1] = cursor

    all_indices = np.concatenate(idx_chunks) if idx_chunks else np.empty(0, dtype=np.int64)
    all_labels = np.concatenate(lbl_chunks) if lbl_chunks else np.empty(0, dtype=np.uint8)

    np.savez_compressed(
        filepath,
        image_ids=np.asarray(image_ids, dtype=str),
        offsets=offsets,
        shapes=shapes,
        pixel_indices=all_indices,
        labels=all_labels,
    )
    return filepath


def load_sampling_manifest(filepath: str | Path) -> dict[str, dict]:
    """Carrega um manifesto de amostragem salvo por `save_sampling_manifest()`."""
    filepath = Path(filepath)
    with np.load(filepath, allow_pickle=False) as archive:
        image_ids = archive["image_ids"]
        offsets = archive["offsets"]
        shapes = archive["shapes"]
        all_indices = archive["pixel_indices"]
        all_labels = archive["labels"]

    manifest: dict[str, dict] = {}
    for i, img_id in enumerate(image_ids.tolist()):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        h, w = int(shapes[i, 0]), int(shapes[i, 1])
        manifest[str(img_id)] = {
            "pixel_indices": all_indices[start:end].astype(np.int64, copy=True),
            "labels": all_labels[start:end].astype(np.uint8, copy=True),
            "shape": (h, w) if (h > 0 and w > 0) else None,
        }
    return manifest


def build_or_load_sampling_manifest(
        dataset_path,
        *,
        split: Literal["train", "test", "val"],
        cache_dir: str | Path | None = None,
        n_road: int = 200,
        n_background: int = 600,
        random_state: int = 42,
        force_rebuild: bool = False,
        verbose: bool = True
) -> dict[str, dict]:
    """
    Carrega o manifesto de amostragem persistido em `cache_dir` ou gera e salva
    um novo manifesto garantindo reutilização exata dos mesmos pixels em E1–E10.
    """
    manifest_file = None
    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        manifest_file = (
            cache_path
            / f"sampling_manifest_{split}_r{n_road}_b{n_background}_s{random_state}.npz"
        )
        if manifest_file.exists() and not force_rebuild:
            manifest = load_sampling_manifest(manifest_file)
            if verbose:
                total_samples = sum(len(v["labels"]) for v in manifest.values())
                print(
                    f"[MANIFEST] Carregado de {manifest_file} "
                    f"| imagens={len(manifest)} | amostras={total_samples}"
                )
            return manifest

    manifest = build_sampling_manifest(
        dataset_path,
        split=split,
        n_road=n_road,
        n_background=n_background,
        random_state=random_state,
        verbose=verbose,
    )

    if manifest_file is not None:
        save_sampling_manifest(manifest, manifest_file)
        if verbose:
            print(f"[MANIFEST] Salvo em {manifest_file}")

    return manifest


def build_rf_dataset(
        dataset_path,
        *,
        experiment,
        split: Literal["train", "test", "val"],
        n_road=200,
        n_background=600,
        random_state=42,
        preprocessed_paths: dict[str, Path | str] | None = None,
        sampling_manifest: dict[str, dict] | None = None,
        return_pixel_indices: bool = False,
        verbose: bool = True
):
    """
    Constrói o dataset de características amostradas para treinamento
    do Random Forest.

    Quando `sampling_manifest` é fornecido, reutiliza exatamente os
    `pixel_indices` e `labels` pré-selecionados para cada imagem (sem chamar
    `sample_pixels()` novamente), garantindo amostragem idêntica entre todos os
    experimentos E1–E10.

    Quando `sampling_manifest` é None, mantém o comportamento original de
    amostragem com `sample_pixels()`.
    """

    if experiment not in RF_EXPERIMENTS:

        raise ValueError(
            f"Experimento desconhecido: {experiment}"
        )

    rng = np.random.default_rng(random_state) if sampling_manifest is None else None

    # --------------------------------------------------------
    # Carregamento dos dados
    # --------------------------------------------------------

    image_paths, label_paths = load_dataset(
        str(dataset_path),
        split=split
    )

    preprocessed_data = load_experiment_preprocessed(
        experiment,
        split=split,
        preprocessed_paths=preprocessed_paths
    )

    X_list = []
    y_list = []
    image_ids_list = []
    pixel_indices_list = []

    # --------------------------------------------------------
    # Processamento das imagens
    # --------------------------------------------------------

    for idx, (image_path, label_path) in enumerate(
            zip(image_paths, label_paths),
            1
    ):

        image_path = Path(image_path)
        label_path = Path(label_path)

        # ----------------------------------------------------
        # Imagem original e máscara
        # ----------------------------------------------------

        img_bgr = load_image_bgr(image_path)
        mask = load_binary_mask(label_path)

        # ----------------------------------------------------
        # Verificação das dimensões
        # ----------------------------------------------------

        if img_bgr.shape[:2] != mask.shape:

            raise ValueError(
                f"Dimensões incompatíveis: {image_path} | "
                f"Imagem: {img_bgr.shape[:2]} | "
                f"Máscara: {mask.shape}"
            )

        # --------------------------------------------------------
        # Amostragem dos pixels (via manifesto ou sob demanda)
        # --------------------------------------------------------

        if sampling_manifest is not None:
            if image_path.stem not in sampling_manifest:
                raise KeyError(
                    f"Imagem '{image_path.stem}' não encontrada no sampling_manifest "
                    f"(partição '{split}')."
                )
            entry = sampling_manifest[image_path.stem]
            expected_shape = entry.get("shape")
            if expected_shape is not None and tuple(expected_shape) != mask.shape:
                raise ValueError(
                    f"Dimensão da máscara diverge do manifesto em '{image_path.stem}': "
                    f"{mask.shape} vs {expected_shape}"
                )
            pixel_indices = np.asarray(entry["pixel_indices"], dtype=np.intp)
            y_img = np.asarray(entry["labels"], dtype=np.uint8)

            # Valida correspondência entre rótulos do manifesto e a máscara real
            mask_labels = (mask.reshape(-1)[pixel_indices] > 0).astype(np.uint8)
            if not np.array_equal(y_img, mask_labels):
                raise ValueError(
                    f"Rótulos do sampling_manifest divergem da máscara em '{image_path.stem}'."
                )
        else:
            pixel_indices, y_img = sample_pixels(
                mask,
                n_road=n_road,
                n_background=n_background,
                rng=rng
            )

        # --------------------------------------------------------
        # Carregamento dos pré-processamentos da imagem atual
        # --------------------------------------------------------

        image_preprocessed = load_image_preprocessed_dict(
            preprocessed_data,
            image_path
        )

        # --------------------------------------------------------
        # Construção das características dos pixels selecionados
        # --------------------------------------------------------

        X_img = build_pixel_features(
            img_bgr,
            pixel_indices=pixel_indices,
            experiment=experiment,
            preprocessed_data=image_preprocessed,
            image_path=image_path
        )

        # --------------------------------------------------------
        # Armazenamento
        # --------------------------------------------------------

        X_list.append(X_img)
        y_list.append(y_img)
        if return_pixel_indices:
            pixel_indices_list.append(np.asarray(pixel_indices, dtype=np.int64))

        image_ids_list.extend(
            [image_path.stem] * len(y_img)
        )

        if verbose:
            print(
                f"[{idx}/{len(image_paths)}] "
                f"{image_path.stem} | "
                f"Amostras: {len(y_img)} | "
                f"Características: {X_img.shape[-1]}"
            )

        # --------------------------------------------------------
        # Liberação de memória
        # --------------------------------------------------------

        del image_preprocessed
        del pixel_indices
        del X_img
        del y_img
        del img_bgr
        del mask

    # --------------------------------------------------------
    # Concatenação das imagens
    # --------------------------------------------------------

    if not X_list:

        raise ValueError(
            f"Nenhuma imagem foi processada na partição {split}."
        )

    X = np.concatenate(
        X_list,
        axis=0
    ).astype(np.float32, copy=False)

    y = np.concatenate(
        y_list,
        axis=0
    ).astype(np.uint8, copy=False)

    image_ids = np.asarray(
        image_ids_list
    )

    # --------------------------------------------------------
    # Resumo
    # --------------------------------------------------------

    if verbose:
        print("\n" + "=" * 60)
        print(f"EXPERIMENTO: {experiment}")
        print(f"PARTIÇÃO: {split}")
        print(f"Imagens processadas: {len(image_paths)}")
        print(f"Formato de X: {X.shape}")
        print(f"Formato de y: {y.shape}")
        print(f"Pixels de estrada: {np.sum(y == 1)}")
        print(f"Pixels de fundo: {np.sum(y == 0)}")
        print(f"Total de amostras: {len(y)}")
        print("=" * 60)

    if return_pixel_indices:
        all_pixel_indices = np.concatenate(pixel_indices_list, axis=0).astype(
            np.int64, copy=False
        )
        return X, y, image_ids, all_pixel_indices

    return X, y, image_ids


def build_or_load_cached_dataset(
        dataset_path,
        *,
        experiment: str,
        split: Literal["train", "test", "val"],
        cache_dir: str | Path | None = None,
        n_road: int = 200,
        n_background: int = 600,
        random_state: int = 42,
        preprocessed_paths: dict[str, Path | str] | None = None,
        sampling_manifest: dict[str, dict] | None = None,
        force_rebuild: bool = False,
        verbose: bool = True
):
    """
    Constrói o conjunto amostrado via `build_rf_dataset()` (reutilizando
    `sampling_manifest` quando fornecido) ou recarrega de cache `.npz` em
    `cache_dir`. Persiste também `pixel_indices` no cache para rastreabilidade.
    """
    cache_file = None
    if cache_dir is not None:
        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        cache_file = (
            cache_path
            / f"{experiment}_{split}_r{n_road}_b{n_background}_s{random_state}.npz"
        )

        if cache_file.exists() and not force_rebuild:
            with np.load(cache_file, allow_pickle=False) as archive:
                X = archive["X"].astype(np.float32, copy=False)
                y = archive["y"].astype(np.uint8, copy=False)
                image_ids = archive["image_ids"]
            if verbose:
                print(
                    f"[CACHE] {experiment}/{split} carregado de {cache_file} "
                    f"| X={X.shape}, road={int(np.sum(y == 1))}, bg={int(np.sum(y == 0))}"
                )
            return X, y, image_ids

    X, y, image_ids, pixel_indices = build_rf_dataset(
        dataset_path,
        experiment=experiment,
        split=split,
        n_road=n_road,
        n_background=n_background,
        random_state=random_state,
        preprocessed_paths=preprocessed_paths,
        sampling_manifest=sampling_manifest,
        return_pixel_indices=True,
        verbose=verbose,
    )

    if cache_file is not None:
        np.savez_compressed(
            cache_file,
            X=X.astype(np.float32, copy=False),
            y=y.astype(np.uint8, copy=False),
            image_ids=np.asarray(image_ids, dtype=str),
            pixel_indices=pixel_indices.astype(np.int64, copy=False),
        )
        if verbose:
            print(f"[CACHE] Salvo em {cache_file}")

    return X, y, image_ids
