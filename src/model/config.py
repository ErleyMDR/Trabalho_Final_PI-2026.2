from pathlib import Path

# ============================================================
# EXPERIMENTOS CATALOGADOS (E1–E10)
# ============================================================

EXPERIMENT_ORDER: tuple[str, ...] = (
    "E1", "E2", "E3", "E4", "E5",
    "E6", "E7", "E8", "E9", "E10",
)

ORIGINAL_EXPERIMENTS: tuple[str, ...] = ("E1", "E2", "E3", "E4", "E5")
BILATERAL_EXPERIMENTS: tuple[str, ...] = ("E6", "E7", "E8", "E9", "E10")

EXPERIMENT_FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    "E1": ("B", "G", "R"),
    "E2": ("B", "G", "R", "Gx", "Gy", "Magnitude"),
    "E3": ("B", "G", "R", "LoG(0.8)"),
    "E4": ("B", "G", "R", "LoG(1.0)"),
    "E5": ("B", "G", "R", "LoG(0.8)", "LoG(1.0)"),
    "E6": ("B'", "G'", "R'"),
    "E7": ("B'", "G'", "R'", "Gx", "Gy", "Magnitude"),
    "E8": ("B'", "G'", "R'", "LoG(0.8)"),
    "E9": ("B'", "G'", "R'", "LoG(1.0)"),
    "E10": ("B'", "G'", "R'", "LoG(0.8)", "LoG(1.0)"),
}

EXPERIMENT_DESCRIPTIONS: dict[str, str] = {
    "E1": "Original (B,G,R)",
    "E2": "Original + Sobel",
    "E3": "Original + LoG(0.8)",
    "E4": "Original + LoG(1.0)",
    "E5": "Original + LoG(0.8, 1.0)",
    "E6": "Bilateral (B',G',R')",
    "E7": "Bilateral + Sobel",
    "E8": "Bilateral + LoG(0.8)",
    "E9": "Bilateral + LoG(1.0)",
    "E10": "Bilateral + LoG(0.8, 1.0)",
}

# ============================================================
# AMOSTRAGEM E AVALIAÇÃO
# ============================================================

DEFAULT_SAMPLING = {
    "n_road": 200,
    "n_background": 600,
    "random_state": 42,
}

DEFAULT_THRESHOLD: float = 0.50

THRESHOLD_GRID: tuple[float, ...] = tuple(
    round(0.10 + 0.05 * i, 2) for i in range(17)
)  # 0.10, 0.15, ..., 0.50, ..., 0.90

DEFAULT_BATCH_SIZE: int = 250_000

DEFAULT_BILATERAL_DIRNAME: str = "Bilateral_d1_0_r20"

# ============================================================
# HIPERPARÂMETROS DE REFERÊNCIA (COMPARAÇÃO CONTROLADA E1–E10)
# ============================================================

BASELINE_HYPERPARAMETERS: dict = {
    "n_estimators": 300,
    "max_features": "sqrt",
    "max_depth": 20,
    "min_samples_split": 2,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
    "class_weight": None,
}

# ============================================================
# CANDIDATOS PARA OTIMIZAÇÃO DE HIPERPARÂMETROS EM `val`
# ============================================================

TUNING_CANDIDATES: tuple[dict, ...] = (
    {
        "config_name": "baseline_d20_l2_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "shallow_d12_l5_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 12,
        "min_samples_split": 2,
        "min_samples_leaf": 5,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "medium_d16_l2_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 16,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "deep_d28_l1_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 28,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "more_trees_d20_l2_n500",
        "n_estimators": 500,
        "max_features": "sqrt",
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "more_features_d20_l5_f05",
        "n_estimators": 300,
        "max_features": 0.5,
        "max_depth": 20,
        "min_samples_split": 4,
        "min_samples_leaf": 5,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "leaf10_d20_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 10,
        "class_weight": None,
        "cpu_only": False,
    },
    {
        "config_name": "unbounded_dNone_l1_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "class_weight": None,
        "cpu_only": True,
    },
    {
        "config_name": "balanced_d20_l2_n300",
        "n_estimators": 300,
        "max_features": "sqrt",
        "max_depth": 20,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "cpu_only": True,
    },
)

# ============================================================
# DIRETÓRIOS PADRÃO DE SAÍDA
# ============================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "results" / "rf"
