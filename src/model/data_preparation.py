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
        split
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

    config = RF_EXPERIMENTS[experiment]

    required = set(config["features"])

    if config["base"] == "bilateral":

        required.add("bilateral")

    preprocessed_data = {}

    for name in required:

        if name not in PREPROCESSED_PATHS:

            raise KeyError(
                f"Caminho não configurado para: {name}"
            )

        preprocessed_data[name] = index_preprocessed_dataset(
            PREPROCESSED_PATHS[name],
            split=split
        )

    return preprocessed_data


def build_rf_dataset(
        dataset_path,
        *,
        experiment,
        split: Literal["train", "test", "val"],
        n_road=200,
        n_background=600,
        random_state=42
):
    """
    Constrói o dataset de características amostradas para treinamento
    do Random Forest.

    O método percorre as imagens da partição selecionada, identifica os
    pixels de estrada e fundo e seleciona uma quantidade limitada de
    amostras de cada classe por imagem.

    As características são construídas somente para os pixels
    selecionados, evitando a criação de uma matriz completa de
    características para cada imagem.

    O OpenCV é utilizado exclusivamente para carregar imagens.
    Todas as transformações são realizadas manualmente com NumPy.

    Parameters
    ----------
    dataset_path : str | Path
        Diretório do dataset original.

    experiment : str
        Identificador do experimento (E1 até E10).

    split : Literal["train", "test", "val"]
        Partição utilizada.

    n_road : int
        Quantidade máxima de pixels de estrada selecionados por imagem.

    n_background : int
        Quantidade máxima de pixels de fundo selecionados por imagem.

    random_state : int
        Semente para reprodução da amostragem.

    Returns
    -------
    X : np.ndarray
        Matriz bidimensional de características, com formato (N, C),
        contendo somente os pixels selecionados.

    y : np.ndarray
        Vetor de classes correspondentes, com formato (N,).
        Os valores são 0 para fundo e 1 para estrada.

    image_ids : np.ndarray
        Identificador da imagem de origem de cada amostra, com formato
        (N,).
    """

    if experiment not in RF_EXPERIMENTS:

        raise ValueError(
            f"Experimento desconhecido: {experiment}"
        )

    rng = np.random.default_rng(random_state)

    # --------------------------------------------------------
    # Carregamento dos dados
    # --------------------------------------------------------

    image_paths, label_paths = load_dataset(
        str(dataset_path),
        split=split
    )

    preprocessed_data = load_experiment_preprocessed(
        experiment,
        split=split
    )

    X_list = []
    y_list = []
    image_ids_list = []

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
        # Imagem original
        # ----------------------------------------------------

        img_bgr = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED
        )

        if img_bgr is None:
            raise ValueError(
                f"Não foi possível carregar a imagem: {image_path}"
            )

        if img_bgr.ndim == 2:
            # Grayscale: replica o canal para obter três características.
            img_bgr = np.repeat(
                img_bgr[..., np.newaxis],
                3,
                axis=2
            )

        elif img_bgr.ndim == 3:

            if img_bgr.shape[2] == 4:
                # Descarta o canal alfa.
                img_bgr = img_bgr[:, :, :3]

            elif img_bgr.shape[2] != 3:
                raise ValueError(
                    f"Número de canais não suportado: {img_bgr.shape}"
                )

        else:
            raise ValueError(
                f"Formato de imagem não suportado: {img_bgr.shape}"
            )

        img_bgr = img_bgr.astype(np.float32)

        # ----------------------------------------------------
        # Máscara
        # ----------------------------------------------------

        mask_raw = cv2.imread(
            str(label_path),
            cv2.IMREAD_UNCHANGED
        )

        if mask_raw is None:

            raise ValueError(
                f"Não foi possível carregar a máscara: {label_path}"
            )

        # Conversão manual para escala de cinza
        if mask_raw.ndim == 3:

            if mask_raw.shape[2] == 4:

                # BGRA -> utiliza os canais B, G e R
                mask_bgr = mask_raw[:, :, :3]

            elif mask_raw.shape[2] == 3:

                # BGR
                mask_bgr = mask_raw

            else:

                raise ValueError(
                    f"Número de canais inválido na máscara: "
                    f"{mask_raw.shape}"
                )

            mask_bgr = mask_bgr.astype(np.float32)

            # Conversão BGR -> escala de cinza
            mask_raw = (
                    0.114 * mask_bgr[:, :, 0] +
                    0.587 * mask_bgr[:, :, 1] +
                    0.299 * mask_bgr[:, :, 2]
            )

        elif mask_raw.ndim != 2:

            raise ValueError(
                f"Formato inválido da máscara: {mask_raw.shape}"
            )

        # Binarização da máscara
        mask = (mask_raw > 0).astype(np.uint8)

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
        # Amostragem dos pixels
        # --------------------------------------------------------

        pixel_indices, y_img = sample_pixels(
            mask,
            n_road=n_road,
            n_background=n_background,
            rng=rng
        )

        # --------------------------------------------------------
        # Carregamento dos pré-processamentos da imagem atual
        # --------------------------------------------------------

        image_preprocessed = {}

        for name, preprocessed_index in preprocessed_data.items():

            file_path = get_preprocessed_file(
                preprocessed_index,
                image_path
            )

            image_preprocessed[name] = {
                image_path.stem: load_preprocessed_file(file_path)
            }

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

        image_ids_list.extend(
            [image_path.stem] * len(y_img)
        )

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
        del mask_raw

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

    return X, y, image_ids