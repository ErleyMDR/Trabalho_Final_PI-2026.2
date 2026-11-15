import os
import time
from pathlib import Path

import cv2
import numpy as np

from dataset.dataset import load_dataset, DATASET_FOLDER, __file__ as dfile
from src.spatial_filters import gaussian_laplacian_filter, sobel_features, bilateral_filter_color
from src.common import convert_2_gray


OUTPUT_FOLDER = Path(os.path.dirname(os.path.realpath(dfile)) + "/output")


def process_LoG_on_dataset(
        sigma: float,
        *,
        dataset_path: str | Path = DATASET_FOLDER,
        output_folder: str | Path = OUTPUT_FOLDER,
        splits: tuple[str, ...] = ("train", "test", "val"),
        overwrite: bool = False
):
    """
    Aplica o filtro Gaussiano-Laplaciano em todas as imagens
    das partições selecionadas do dataset.

    Os resultados são armazenados como arrays NumPy float32,
    preservando as respostas positivas e negativas da LoG.

    Estrutura de saída:
        output_folder/
            LoG{sigma}/
                train/
                test/
                val/

    Args:
        sigma:
            Desvio padrão utilizado na suavização Gaussiana.

        dataset_path:
            Diretório raiz do dataset.

        output_folder:
            Diretório onde os resultados serão armazenados.

        splits:
            Partições do dataset que serão processadas.

        overwrite:
            Se True, sobrescreve resultados existentes.
            Se False, ignora arquivos já processados.
    """


    valid_splits = {"train", "test", "val"}

    if not set(splits).issubset(valid_splits):
        raise ValueError(
            f"Partições inválidas. Utilize: {valid_splits}"
        )

    dataset_path = Path(dataset_path)
    output_folder = Path(output_folder)

    # Diretório específico da configuração LoG.
    log_folder = output_folder / f"LoG{str(sigma).replace('.', '_')}"

    print("=" * 70)
    print(f"PROCESSAMENTO DO DATASET - LoG (sigma={sigma})")
    print("=" * 70)
    print(f"Dataset: {dataset_path}")
    print(f"Saída:   {log_folder}")
    print(f"Partições: {', '.join(splits)}")
    print(f"Sobrescrever arquivos: {overwrite}")
    print()

    start_time = time.perf_counter()

    total_processed = 0
    total_skipped = 0
    total_errors = 0

    # Processa cada partição.
    for split in splits:

        print("-" * 70)
        print(f"PARTIÇÃO: {split.upper()}")
        print("-" * 70)

        image_paths, _ = load_dataset(
            str(dataset_path),
            split=split
        )

        total_images = len(image_paths)

        if total_images == 0:
            print("Nenhuma imagem encontrada nesta partição.\n")
            continue

        # Diretório de saída da partição.
        split_output = log_folder / split
        split_output.mkdir(parents=True, exist_ok=True)

        print(f"Imagens encontradas: {total_images}\n")

        split_processed = 0
        split_skipped = 0
        split_errors = 0

        for index, image_path in enumerate(image_paths, start=1):

            image_path = Path(image_path)

            # Substitui a extensão original por .npy.
            output_path = split_output / f"{image_path.stem}.npy"

            # Evita recalcular imagens já processadas.
            if output_path.exists() and not overwrite:

                split_skipped += 1
                total_skipped += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[IGNORADA] {image_path.name}"
                )

                continue

            try:
                # Leitura da imagem em escala de cinza.
                img = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_UNCHANGED
                )

                if img is None:
                    raise ValueError(
                        "Não foi possível carregar a imagem."
                    )

                img = convert_2_gray(img)

                # Preserva a precisão numérica da resposta LoG.
                img = img.astype(np.float32)

                # Aplicação do filtro Gaussiano-Laplaciano.
                log_result = gaussian_laplacian_filter(
                    img,
                    sigma=sigma
                )

                log_result = np.asarray(
                    log_result,
                    dtype=np.float32
                )

                if not np.all(np.isfinite(log_result)):
                    raise ValueError(
                        "A resposta LoG contém NaN ou infinito."
                    )

                # Salva o resultado sem clipping ou normalização.
                np.save(
                    output_path,
                    log_result
                )

                split_processed += 1
                total_processed += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[OK] {image_path.name} "
                    f"-> {output_path.name} "
                    f"| min={log_result.min():.3f} "
                    f"max={log_result.max():.3f}"
                )

            except Exception as error:

                split_errors += 1
                total_errors += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[ERRO] {image_path.name}: {error}"
                )

        print()
        print(f"Resumo da partição {split}:")
        print(f"  Processadas: {split_processed}")
        print(f"  Ignoradas:   {split_skipped}")
        print(f"  Erros:       {split_errors}")
        print()

    elapsed_time = time.perf_counter() - start_time

    print("=" * 70)
    print("PROCESSAMENTO FINALIZADO")
    print("=" * 70)
    print(f"Sigma:              {sigma}")
    print(f"Imagens processadas: {total_processed}")
    print(f"Imagens ignoradas:   {total_skipped}")
    print(f"Erros:               {total_errors}")
    print(f"Tempo total:         {elapsed_time:.2f} segundos")

    if total_processed > 0:
        print(
            f"Tempo médio:        "
            f"{elapsed_time / total_processed:.2f} segundos/imagem"
        )

    print(f"Diretório de saída:  {log_folder}")
    print("=" * 70)


def process_Sobel_on_dataset(
        *,
        dataset_path: str | Path = DATASET_FOLDER,
        output_folder: str | Path = OUTPUT_FOLDER,
        splits: tuple[str, ...] = ("train", "test", "val"),
        overwrite: bool = False
):
    """
    Aplica o filtro Sobel em todas as imagens das partições
    selecionadas do dataset.

    Os resultados são armazenados como arrays NumPy float32,
    preservando Gx, Gy e a magnitude do gradiente.

    Estrutura de saída:
        output_folder/
            Sobel/
                train/
                test/
                val/

    Cada imagem gera um arquivo .npz contendo:
        gx
        gy
        magnitude

    Args:
        dataset_path:
            Diretório raiz do dataset.

        output_folder:
            Diretório onde os resultados serão armazenados.

        splits:
            Partições do dataset que serão processadas.

        overwrite:
            Se True, sobrescreve resultados existentes.
            Se False, ignora arquivos já processados.
    """

    valid_splits = {"train", "test", "val"}

    if not set(splits).issubset(valid_splits):
        raise ValueError(
            f"Partições inválidas. Utilize: {valid_splits}"
        )

    dataset_path = Path(dataset_path)
    output_folder = Path(output_folder)

    # Diretório específico do Sobel.
    sobel_folder = output_folder / "Sobel"

    print("=" * 70)
    print("PROCESSAMENTO DO DATASET - SOBEL")
    print("=" * 70)
    print(f"Dataset: {dataset_path}")
    print(f"Saída:   {sobel_folder}")
    print(f"Partições: {', '.join(splits)}")
    print(f"Sobrescrever arquivos: {overwrite}")
    print()

    start_time = time.perf_counter()

    total_processed = 0
    total_skipped = 0
    total_errors = 0

    # Processa cada partição.
    for split in splits:

        print("-" * 70)
        print(f"PARTIÇÃO: {split.upper()}")
        print("-" * 70)

        image_paths, _ = load_dataset(
            str(dataset_path),
            split=split
        )

        total_images = len(image_paths)

        if total_images == 0:
            print("Nenhuma imagem encontrada nesta partição.\n")
            continue

        # Diretório de saída da partição.
        split_output = sobel_folder / split
        split_output.mkdir(parents=True, exist_ok=True)

        print(f"Imagens encontradas: {total_images}\n")

        split_processed = 0
        split_skipped = 0
        split_errors = 0

        for index, image_path in enumerate(image_paths, start=1):

            image_path = Path(image_path)

            # Utiliza apenas o nome da imagem, sem reproduzir
            # os diretórios intermediários do dataset.
            output_path = split_output / f"{image_path.stem}.npz"

            # Evita recalcular imagens já processadas.
            if output_path.exists() and not overwrite:

                split_skipped += 1
                total_skipped += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[IGNORADA] {image_path.name}"
                )

                continue

            try:
                # Leitura da imagem.
                img = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_UNCHANGED
                )

                if img is None:
                    raise ValueError(
                        "Não foi possível carregar a imagem."
                    )

                # Conversão para escala de cinza.
                img = convert_2_gray(img)

                # Preserva a precisão numérica.
                img = img.astype(np.float32)

                # Aplicação do filtro Sobel.
                gx, gy, magnitude = sobel_features(img)

                # Conversão para float32.
                gx = gx.astype(np.float32)
                gy = gy.astype(np.float32)
                magnitude = magnitude.astype(np.float32)

                # Verifica valores inválidos.
                if not (
                        np.all(np.isfinite(gx))
                        and np.all(np.isfinite(gy))
                        and np.all(np.isfinite(magnitude))
                ):
                    raise ValueError(
                        "As respostas Sobel contêm NaN ou infinito."
                    )

                # Armazena as três características.
                np.savez(
                    output_path,
                    gx=gx,
                    gy=gy,
                    magnitude=magnitude
                )

                split_processed += 1
                total_processed += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[OK] {image_path.name} "
                    f"-> {output_path.name} "
                    f"| Gx=[{gx.min():.2f}, {gx.max():.2f}] "
                    f"| Gy=[{gy.min():.2f}, {gy.max():.2f}] "
                    f"| Mag=[{magnitude.min():.2f}, {magnitude.max():.2f}]"
                )

            except Exception as error:

                split_errors += 1
                total_errors += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[ERRO] {image_path.name}: {error}"
                )

        print()
        print(f"Resumo da partição {split}:")
        print(f"  Processadas: {split_processed}")
        print(f"  Ignoradas:   {split_skipped}")
        print(f"  Erros:       {split_errors}")
        print()

    elapsed_time = time.perf_counter() - start_time

    print("=" * 70)
    print("PROCESSAMENTO FINALIZADO")
    print("=" * 70)
    print(f"Imagens processadas: {total_processed}")
    print(f"Imagens ignoradas:   {total_skipped}")
    print(f"Erros:               {total_errors}")
    print(f"Tempo total:         {elapsed_time:.2f} segundos")

    if total_processed > 0:
        print(
            f"Tempo médio:        "
            f"{elapsed_time / total_processed:.2f} segundos/imagem"
        )

    print(f"Diretório de saída:  {sobel_folder}")
    print("=" * 70)


def process_bilateral_on_dataset(
        sigma_d: float,
        sigma_r: float,
        *,
        dataset_path: str | Path = DATASET_FOLDER,
        output_folder: str | Path = OUTPUT_FOLDER,
        splits: tuple[str, ...] = ("train", "test", "val"),
        radius: int | None = None,
        padding: str = "reflect",
        overwrite: bool = False
):
    """
    Aplica o filtro bilateral manualmente em todas as imagens
    das partições selecionadas do dataset.

    Os resultados são armazenados como arrays NumPy float32,
    preservando as intensidades resultantes da filtragem.

    Estrutura de saída:
        output_folder/
            Bilateral_d{sigma_d}_r{sigma_r}/
                train/
                test/
                val/

    Args:
        sigma_d:
            Desvio padrão espacial do filtro bilateral.

        sigma_r:
            Desvio padrão da diferença de intensidade.

        dataset_path:
            Diretório raiz do dataset.

        output_folder:
            Diretório onde os resultados serão armazenados.

        splits:
            Partições do dataset que serão processadas.

        radius:
            Raio da vizinhança espacial.
            Caso None, utiliza ceil(2 * sigma_d).

        padding:
            Modo de padding utilizado pelo np.pad.

        overwrite:
            Se True, sobrescreve resultados existentes.
            Se False, ignora arquivos já processados.
    """

    # --------------------------------------------------------
    # Validação dos parâmetros
    # --------------------------------------------------------

    if sigma_d <= 0:
        raise ValueError(
            "sigma_d deve ser positivo."
        )

    if sigma_r <= 0:
        raise ValueError(
            "sigma_r deve ser positivo."
        )

    valid_splits = {"train", "test", "val"}

    if not set(splits).issubset(valid_splits):
        raise ValueError(
            f"Partições inválidas. Utilize: {valid_splits}"
        )

    if len(splits) != len(set(splits)):
        raise ValueError(
            "Existem partições duplicadas na configuração."
        )

    if radius is not None and radius < 1:
        raise ValueError(
            "radius deve ser maior ou igual a 1."
        )

    # --------------------------------------------------------
    # Configuração dos diretórios
    # --------------------------------------------------------

    dataset_path = Path(dataset_path)
    output_folder = Path(output_folder)

    if radius is None:
        radius = int(np.ceil(2 * sigma_d))

    kernel_size = 2 * radius + 1

    # Diretório específico da configuração bilateral.
    bilateral_folder = (
            output_folder /
            f"Bilateral_d{str(sigma_d).replace('.', '_')}_r{str(sigma_r).replace('.', '_')}"
    )

    print("=" * 70)
    print("PROCESSAMENTO DO DATASET - FILTRO BILATERAL")
    print("=" * 70)

    print(f"Dataset:       {dataset_path}")
    print(f"Saída:         {bilateral_folder}")
    print(f"Sigma espacial: {sigma_d}")
    print(f"Sigma intensidade: {sigma_r}")
    print(f"Raio:          {radius}")
    print(f"Kernel:        {kernel_size}x{kernel_size}")
    print(f"Padding:       {padding}")
    print(f"Partições:     {', '.join(splits)}")
    print(f"Sobrescrever arquivos: {overwrite}")

    print()

    start_time = time.perf_counter()

    total_processed = 0
    total_skipped = 0
    total_errors = 0

    # --------------------------------------------------------
    # Processamento das partições
    # --------------------------------------------------------

    for split in splits:

        print("-" * 70)
        print(f"PARTIÇÃO: {split.upper()}")
        print("-" * 70)

        image_paths, _ = load_dataset(
            str(dataset_path),
            split=split
        )

        total_images = len(image_paths)

        if total_images == 0:

            print(
                "Nenhuma imagem encontrada nesta partição.\n"
            )

            continue

        # Diretório de saída da partição.
        split_output = bilateral_folder / split

        split_output.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"Imagens encontradas: {total_images}\n")

        split_processed = 0
        split_skipped = 0
        split_errors = 0

        # ----------------------------------------------------
        # Processamento individual das imagens
        # ----------------------------------------------------

        for index, image_path in enumerate(
                image_paths,
                start=1
        ):

            image_path = Path(image_path)

            # Substitui a extensão original por .npy.
            output_path = (
                    split_output /
                    f"{image_path.stem}.npy"
            )

            # Evita recalcular imagens já processadas.
            if output_path.exists() and not overwrite:

                split_skipped += 1
                total_skipped += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[IGNORADA] {image_path.name}"
                )

                continue

            try:

                # ------------------------------------------------
                # Leitura da imagem
                # ------------------------------------------------

                img = cv2.imread(
                    str(image_path),
                    cv2.IMREAD_UNCHANGED
                )

                if img is None:

                    raise ValueError(
                        "Não foi possível carregar a imagem."
                    )

                # Preserva a precisão numérica.
                img = img.astype(np.float32)

                # ------------------------------------------------
                # Aplicação do filtro bilateral
                # ------------------------------------------------

                bilateral_result = bilateral_filter_color(
                    img,
                    sigma_space=sigma_d,
                    sigma_color=sigma_r,
                    radius=radius,
                    padding=padding
                )

                bilateral_result = np.asarray(
                    bilateral_result,
                    dtype=np.float32
                )

                # ------------------------------------------------
                # Validação dos resultados
                # ------------------------------------------------

                if bilateral_result.shape != img.shape:

                    raise ValueError(
                        "Dimensões da resposta bilateral "
                        "diferentes das dimensões da imagem original."
                    )

                if not np.all(
                        np.isfinite(bilateral_result)
                ):

                    raise ValueError(
                        "A resposta bilateral contém NaN ou infinito."
                    )

                # ------------------------------------------------
                # Salvamento
                # ------------------------------------------------

                np.save(
                    output_path,
                    bilateral_result
                )

                split_processed += 1
                total_processed += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[OK] {image_path.name} "
                    f"-> {output_path.name} "
                    f"| min={bilateral_result.min():.3f} "
                    f"max={bilateral_result.max():.3f}"
                )

            except Exception as error:

                split_errors += 1
                total_errors += 1

                print(
                    f"[{index:04d}/{total_images:04d}] "
                    f"[ERRO] {image_path.name}: {error}"
                )

        # ----------------------------------------------------
        # Resumo da partição
        # ----------------------------------------------------

        print()

        print(f"Resumo da partição {split}:")
        print(f"  Processadas: {split_processed}")
        print(f"  Ignoradas:   {split_skipped}")
        print(f"  Erros:       {split_errors}")

        print()

    # --------------------------------------------------------
    # Resumo geral
    # --------------------------------------------------------

    elapsed_time = time.perf_counter() - start_time

    print("=" * 70)
    print("PROCESSAMENTO FINALIZADO")
    print("=" * 70)

    print(f"Sigma espacial:       {sigma_d}")
    print(f"Sigma intensidade:    {sigma_r}")
    print(f"Kernel:               {kernel_size}x{kernel_size}")

    print(f"Imagens processadas:  {total_processed}")
    print(f"Imagens ignoradas:    {total_skipped}")
    print(f"Erros:                {total_errors}")

    print(f"Tempo total:          {elapsed_time:.2f} segundos")

    if total_processed > 0:

        print(
            f"Tempo médio:          "
            f"{elapsed_time / total_processed:.2f} segundos/imagem"
        )

    print(f"Diretório de saída:   {bilateral_folder}")

    print("=" * 70)


# Valores de sigma utilizados para LoG obtidos após avaliação de experimentos
SIGMA_VALUES = (0.8, 1.0)

# Valores de sigma espacial e sigma r para Bilateral obtidos após avaliação de experimentos
SIGMA_D = 1.0
SIGMA_R = 20

# Defina caso queira processar apenas para um filtro
process_log = False
process_sobel = False
process_bilateral = True


if __name__ == '__main__':
    if process_log:
        for sigma in SIGMA_VALUES:
            process_LoG_on_dataset(sigma, overwrite=True)

    if process_sobel:
        process_Sobel_on_dataset(overwrite=True)

    if process_bilateral:
        process_bilateral_on_dataset(SIGMA_D, SIGMA_R, overwrite=True)
