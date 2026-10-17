from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def load_dataset(dataset_path: str):
    dataset_path = Path(dataset_path)

    image_paths = []
    labels = []

    for class_dir in sorted(dataset_path.iterdir()):
        if not class_dir.is_dir():
            continue

        label = class_dir.name

        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image_paths.append(str(image_path))
            labels.append(label)

    return image_paths, labels