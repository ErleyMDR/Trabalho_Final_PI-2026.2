from dataset.dataset import load_dataset
import os

DATASET_PATH: str = os.path.dirname(os.path.abspath(__file__)) + "/dataset/massachusetts-roads/tiff/test"

if __name__ == '__main__':
    load_dataset(DATASET_PATH, split="train")