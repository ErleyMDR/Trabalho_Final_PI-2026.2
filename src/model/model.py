from sklearn.ensemble import RandomForestClassifier
from dataset.dataset import DATASET_FOLDER
from data_preparation import build_rf_dataset

# ============================================================
# HIPER PARAMETROS DO CLASSIFICADOR RANDOM FOREST
# ============================================================


HYPER_PARAMETERS = {
    "n_estimators": 200, "max_features": "sqrt", "max_depth": 20,
    "min_samples_split": 2, "min_samples_leaf": 2, "random_state": 42,
    "n_jobs": -1, "class_weight": None
}


model = RandomForestClassifier(
    n_estimators=HYPER_PARAMETERS["n_estimators"],
    max_features=HYPER_PARAMETERS["max_features"],
    max_depth=HYPER_PARAMETERS["max_depth"],
    min_samples_split=HYPER_PARAMETERS["min_samples_split"],
    min_samples_leaf=HYPER_PARAMETERS["min_samples_leaf"],
    random_state=HYPER_PARAMETERS["random_state"],
    n_jobs=HYPER_PARAMETERS["n_jobs"],
    class_weight=HYPER_PARAMETERS["class_weight"]
)


# Main apenas para teste do método build_rf_dataset()
if __name__ == '__main__':
    X_train, y_train, train_ids = build_rf_dataset(
        DATASET_FOLDER,
        experiment="E10",
        split="train",
        n_road=200,
        n_background=600,
        random_state=42
    )

    print(X_train.shape)
    print()
    print(y_train.shape)
    print()
    print()
    print(train_ids)