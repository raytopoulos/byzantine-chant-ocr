"""
Known embeddings

This script runs every image of the dataset through the ONNX model and saves
the embeddings with their labels. The app compares new signs with them, next to
the user's corrections. Run it again for every new model: embeddings of
different models can't be compared.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.append("../src")
from embeddings import Embeddings, embed, has_embedding
from model import load_onnx_model
from model_metadata import load_metadata


def create_reference(model, metadata, dataset_dir):
    labels, vectors = [], []

    for label in metadata.classes:
        paths = sorted((Path(dataset_dir) / label).glob("*.png"))
        if not paths:
            print(f"Warning: the dataset has no images of {label}")

        for path in paths:
            # Unlike cv2.imread, this works with non-ASCII paths on Windows
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
            labels.append(label)
            vectors.append(embed(image, model))

    if not vectors:
        sys.exit(f"No images found in {dataset_dir}")

    return Embeddings(metadata.model_version, labels, np.stack(vectors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Saves the embeddings of the dataset for a model"
    )

    parser.add_argument(
        "-i",
        help="Relative path to the ONNX model file",
        default="../models/current_model.onnx",
    )

    parser.add_argument(
        "--meta",
        help="Relative path to the model's metadata file",
        default="../models/metadata.json",
    )

    parser.add_argument(
        "--dataset",
        help="Relative path to the dataset, with a folder of images per class",
        default="../data/dataset",
    )

    parser.add_argument(
        "-o",
        help="Relative path to the output file",
        default="../models/reference.npz",
    )
    args = parser.parse_args()

    model = load_onnx_model(args.i)
    if not has_embedding(model):
        sys.exit("The model has no embedding output. Export it again.")

    reference = create_reference(model, load_metadata(args.meta), args.dataset)
    reference.save(args.o)
    print(
        f"Saved {len(reference)} embeddings of {len(set(reference.labels))} classes "
        f"for model {reference.model_version} to {args.o}"
    )
