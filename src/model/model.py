import subprocess
import time
import warnings
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import psutil
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier

from src.metrics import calculate_metrics
from src.model.config import BASELINE_HYPERPARAMETERS

# Mantido por retrocompatibilidade com código pré-existente.
HYPER_PARAMETERS = dict(BASELINE_HYPERPARAMETERS)


def get_process_ram_mb() -> float:
    """Retorna o uso atual de memória RSS do processo em MB."""
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def get_gpu_info() -> dict | None:
    """
    Consulta `nvidia-smi` para obter nome da GPU e memória total/utilizada.
    Retorna None caso nenhuma GPU NVIDIA esteja acessível.
    """
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return None

    if not output:
        return None

    first_line = output.splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 3:
        return None

    return {
        "name": parts[0],
        "vram_total_mb": float(parts[1]),
        "vram_used_mb": float(parts[2]),
    }


def is_cuml_available() -> bool:
    """Verifica se RAPIDS cuML está instalado e há GPU NVIDIA disponível."""
    if get_gpu_info() is None:
        return False
    try:
        import cuml.ensemble  # noqa: F401
        return True
    except Exception:
        return False


def resolve_backend(
    backend: Literal["auto", "cpu", "gpu"] = "auto"
) -> Literal["cpu", "gpu"]:
    """Resolve o backend efetivo de execução (`cpu` ou `gpu`)."""
    if backend == "cpu":
        return "cpu"

    if backend == "gpu":
        if not is_cuml_available():
            raise RuntimeError(
                "Backend 'gpu' solicitado, mas GPU NVIDIA ou RAPIDS cuML "
                "não estão disponíveis neste ambiente."
            )
        return "gpu"

    if backend == "auto":
        return "gpu" if is_cuml_available() else "cpu"

    raise ValueError(f"Backend inválido: {backend}. Use 'auto', 'cpu' ou 'gpu'.")


def _to_numpy_array(arr) -> np.ndarray:
    """Converte saída NumPy, CuPy ou cuDF para `np.ndarray` de forma segura."""
    if hasattr(arr, "get"):
        return np.asarray(arr.get())
    if hasattr(arr, "to_numpy"):
        return np.asarray(arr.to_numpy())
    return np.asarray(arr)


class RFModelWrapper:
    """
    Interface unificada para o classificador Random Forest suportando:
      - CPU: `sklearn.ensemble.RandomForestClassifier`
      - GPU: `cuml.ensemble.RandomForestClassifier` (RAPIDS)

    Garante mesma API de treinamento, predição de probabilidade, persistência
    e cálculo de importância de características nos dois ambientes.
    """

    def __init__(
        self,
        params: dict | None = None,
        *,
        backend: Literal["auto", "cpu", "gpu"] = "auto",
        cuml_n_bins: int = 128,
    ):
        self.requested_backend = backend
        self.backend: Literal["cpu", "gpu"] = resolve_backend(backend)
        self.cuml_n_bins = int(cuml_n_bins)

        merged = dict(BASELINE_HYPERPARAMETERS)
        if params:
            merged.update(params)
        merged.pop("config_name", None)
        merged.pop("cpu_only", None)
        self.params = merged

        self.estimator = self._build_estimator()
        self.train_stats: dict = {}
        self.feature_names: tuple[str, ...] = ()

    def _build_estimator(self):
        p = self.params

        if self.backend == "cpu":
            return SklearnRandomForestClassifier(
                n_estimators=int(p["n_estimators"]),
                max_features=p["max_features"],
                max_depth=p["max_depth"],
                min_samples_split=int(p["min_samples_split"]),
                min_samples_leaf=int(p["min_samples_leaf"]),
                random_state=int(p["random_state"]),
                n_jobs=int(p.get("n_jobs", -1)),
                class_weight=p.get("class_weight", None),
            )

        # Backend GPU via RAPIDS cuML
        from cuml.ensemble import RandomForestClassifier as CumlRandomForestClassifier

        max_depth = p["max_depth"]
        if max_depth is None:
            warnings.warn(
                "cuML RandomForestClassifier exige `max_depth` finito; "
                "ajustando automaticamente para 20 no modo GPU.",
                RuntimeWarning,
            )
            max_depth = 20

        if p.get("class_weight") is not None:
            warnings.warn(
                "cuML RandomForestClassifier não suporta `class_weight` nativo; "
                "o balanceamento depende da amostragem (n_road / n_background).",
                RuntimeWarning,
            )

        return CumlRandomForestClassifier(
            n_estimators=int(p["n_estimators"]),
            max_features=p["max_features"],
            max_depth=int(max_depth),
            min_samples_split=int(p["min_samples_split"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            n_bins=self.cuml_n_bins,
            random_state=int(p["random_state"]),
            n_streams=1,
            output_type="numpy",
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> "RFModelWrapper":
        X_train = np.ascontiguousarray(X_train, dtype=np.float32)
        classes, counts = np.unique(y_train, return_counts=True)

        if len(classes) < 2 or not ({0, 1}.issubset(set(classes.tolist()))):
            raise ValueError(
                f"O conjunto de treinamento deve conter ambas as classes (0 e 1). "
                f"Classes encontradas: {dict(zip(classes.tolist(), counts.tolist()))}"
            )

        if feature_names is not None:
            self.feature_names = tuple(feature_names)
        else:
            self.feature_names = tuple(f"f{i}" for i in range(X_train.shape[1]))

        y_fit = (
            np.ascontiguousarray(y_train, dtype=np.int32)
            if self.backend == "gpu"
            else np.ascontiguousarray(y_train, dtype=np.uint8)
        )

        ram_before = get_process_ram_mb()
        gpu_before = get_gpu_info() if self.backend == "gpu" else None
        t0 = time.perf_counter()

        self.estimator.fit(X_train, y_fit)

        train_time_s = time.perf_counter() - t0
        ram_after = get_process_ram_mb()
        gpu_after = get_gpu_info() if self.backend == "gpu" else None

        self.train_stats = {
            "backend": self.backend,
            "n_samples": int(X_train.shape[0]),
            "n_features": int(X_train.shape[1]),
            "n_road_samples": int(np.sum(y_train == 1)),
            "n_background_samples": int(np.sum(y_train == 0)),
            "train_time_s": float(train_time_s),
            "ram_before_mb": float(ram_before),
            "ram_after_mb": float(ram_after),
            "ram_delta_mb": float(ram_after - ram_before),
            "vram_after_mb": float(gpu_after["vram_used_mb"]) if gpu_after else None,
            "gpu_name": gpu_before["name"] if gpu_before else None,
        }
        return self

    def predict_road_proba(self, X: np.ndarray) -> np.ndarray:
        """Retorna vetor 1D float32 com a probabilidade da classe estrada (1)."""
        X_arr = np.ascontiguousarray(X, dtype=np.float32)
        probas = _to_numpy_array(self.estimator.predict_proba(X_arr))

        if probas.ndim == 2 and probas.shape[1] >= 2:
            road_proba = probas[:, 1]
        elif probas.ndim == 1:
            road_proba = probas
        else:
            raise ValueError(f"Formato inesperado em predict_proba(): {probas.shape}")

        return np.asarray(road_proba, dtype=np.float32)

    def predict(self, X: np.ndarray, *, threshold: float = 0.50) -> np.ndarray:
        """Retorna predições binárias (0 = fundo, 1 = estrada) para um limiar."""
        return (self.predict_road_proba(X) >= float(threshold)).astype(np.uint8)

    def compute_feature_importances(
        self,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        threshold: float = 0.50,
        n_repeats: int = 5,
        max_samples: int = 50_000,
        random_state: int = 42,
    ) -> list[dict]:
        """
        Calcula importância das características:
          - `mdi_importance`: Mean Decrease in Impurity (nativo do scikit-learn;
            None no cuML).
          - `perm_f1_drop_mean` / `perm_f1_drop_std`: Permutation Importance
            baseada na queda de F1-score sobre `(X_val, y_val)` — compatível
            tanto com CPU quanto com GPU.
        """
        names = tuple(feature_names) if feature_names is not None else self.feature_names

        mdi = None
        if hasattr(self.estimator, "feature_importances_"):
            try:
                mdi = _to_numpy_array(self.estimator.feature_importances_).astype(np.float64)
            except Exception:
                mdi = None

        perm_means = None
        perm_stds = None

        if X_val is not None and y_val is not None and len(X_val) > 0:
            rng = np.random.default_rng(random_state)
            X_eval = np.asarray(X_val, dtype=np.float32)
            y_eval = np.asarray(y_val, dtype=np.uint8)

            if len(X_eval) > max_samples:
                idx = rng.choice(len(X_eval), size=max_samples, replace=False)
                X_eval = X_eval[idx].copy()
                y_eval = y_eval[idx].copy()
            else:
                X_eval = X_eval.copy()

            base_pred = self.predict(X_eval, threshold=threshold)
            base_f1 = calculate_metrics(base_pred, y_eval)["f1"]

            n_features = X_eval.shape[1]
            perm_means = np.zeros(n_features, dtype=np.float64)
            perm_stds = np.zeros(n_features, dtype=np.float64)

            for col in range(n_features):
                original_col = X_eval[:, col].copy()
                drops = []
                for _ in range(n_repeats):
                    X_eval[:, col] = rng.permutation(original_col)
                    perm_pred = self.predict(X_eval, threshold=threshold)
                    perm_f1 = calculate_metrics(perm_pred, y_eval)["f1"]
                    drops.append(base_f1 - perm_f1)
                X_eval[:, col] = original_col
                perm_means[col] = float(np.mean(drops))
                perm_stds[col] = float(np.std(drops))

        n_cols = len(names)
        rows = []
        for idx in range(n_cols):
            rows.append(
                {
                    "feature_index": idx,
                    "feature_name": names[idx],
                    "mdi_importance": float(mdi[idx]) if mdi is not None else None,
                    "perm_f1_drop_mean": (
                        float(perm_means[idx]) if perm_means is not None else None
                    ),
                    "perm_f1_drop_std": (
                        float(perm_stds[idx]) if perm_stds is not None else None
                    ),
                }
            )
        return rows

    def save(self, filepath: str | Path) -> float:
        """Serializa o modelo com `joblib` e retorna o tamanho em MB."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "backend": self.backend,
                "params": self.params,
                "cuml_n_bins": self.cuml_n_bins,
                "feature_names": self.feature_names,
                "train_stats": self.train_stats,
                "estimator": self.estimator,
            },
            filepath,
            compress=3,
        )
        return filepath.stat().st_size / (1024.0 * 1024.0)

    @classmethod
    def load(cls, filepath: str | Path) -> "RFModelWrapper":
        """Recarrega um modelo previamente salvo por `save()`."""
        payload = joblib.load(filepath)
        wrapper = cls.__new__(cls)
        wrapper.requested_backend = payload["backend"]
        wrapper.backend = payload["backend"]
        wrapper.params = payload["params"]
        wrapper.cuml_n_bins = payload.get("cuml_n_bins", 128)
        wrapper.feature_names = tuple(payload.get("feature_names", ()))
        wrapper.train_stats = payload.get("train_stats", {})
        wrapper.estimator = payload["estimator"]
        return wrapper


def create_rf_model(
    params: dict | None = None,
    *,
    backend: Literal["auto", "cpu", "gpu"] = "auto",
    cuml_n_bins: int = 128,
) -> RFModelWrapper:
    """Factory conveniente para instanciar `RFModelWrapper`."""
    return RFModelWrapper(params=params, backend=backend, cuml_n_bins=cuml_n_bins)
