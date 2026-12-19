"""
Train a shallow classifier on embeddings of labelled clips, then score every query set clip with it.

Follows https://opensoundscape.org/en/latest/tutorials/transfer_learning.html: the training clips
are embedded with the embedding model, and an MLPClassifier is fit on the embeddings.

Input (paths and settings in cfg/global.yaml and shallow_classifier.yaml):
    training_csv_path    columns: file (full path), start_time, end_time, then one 0/1 column per
                         class (all zeros = negative example)
    <full_embeddings_dir>/<deployment>/*_embeddings.h5    query set embeddings from 0.embed_and_index.py
Output, in <outputs>/shallow_classifier:
    classifier.pth        the trained classifier (opensoundscape MLPClassifier)
    <class>_scores.csv    for each class, the n_results highest scoring query set clips, ranked.
                          Columns: file, start_time, end_time, score (classifier output, before the sigmoid)

    python analysis/shallow-classifier/shallow_classifier.py
"""

import os
from glob import glob

import h5py
import numpy as np
import pandas as pd
import torch
from utils.helpers import load_config, load_model, read_embedding_clips
from opensoundscape.ml.shallow_classifier import MLPClassifier
from sklearn.model_selection import train_test_split


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cfg", "global.yaml")
CLASSIFIER_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shallow_classifier.yaml")

CLIP_COLUMNS = ["file", "start_time", "end_time"]


#----------------------------------------------------------------------
# Functions

def read_training_labels(training_csv_path):
    """Labels as a table indexed by (file, start_time, end_time) with one 0/1 column per class.

    Clips whose audio file is missing are listed and left out.
    """
    labels = pd.read_csv(training_csv_path).set_index(CLIP_COLUMNS)
    missing = ~labels.index.get_level_values("file").map(os.path.isfile).values
    if missing.any():
        print(f"Leaving out {missing.sum()} training clips with missing audio files:")
        print("\n".join(sorted(set(labels.index[missing].get_level_values("file")))))
    return labels[~missing]


def score_query_set(classifier, full_embeddings_dir):
    """Classifier scores of every query set clip, as a table with columns file, start_time, end_time and one per class."""
    scores = []
    for h5_path in sorted(glob(str(full_embeddings_dir / "*" / "*_embeddings.h5"))):
        with h5py.File(h5_path, "r") as h5:
            clips = read_embedding_clips(h5)
            embedding_values = torch.tensor(h5["embeddings"][:], dtype=torch.float32)
        clip_scores = pd.DataFrame(classifier(embedding_values).detach().numpy(), columns=classifier.classes)
        clip_scores.insert(0, "end_time", clips["end_time"])
        clip_scores.insert(0, "start_time", clips["start_time"])
        clip_scores.insert(0, "file", clips["file"])
        scores.append(clip_scores)
    return pd.concat(scores, ignore_index=True)


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    config = load_config(CONFIG_PATH, CLASSIFIER_CONFIG_PATH)
    torch.manual_seed(config["random_seed"])
    np.random.seed(config["random_seed"])

    labels = read_training_labels(config["training_csv_path"])
    classes = list(labels.columns)
    print(f"{len(labels)} training clips, classes: {classes}")
    print(labels.sum().to_string())

    model = load_model(config["model"])
    embeddings = model.embed(
        pd.DataFrame(index=labels.index),
        batch_size=config["embed_batch_size"],
        num_workers=config["embed_num_workers"],
        return_dfs=False,
    )

    if config["validation_fraction"]:
        train_embeddings, validation_embeddings, train_labels, validation_labels = train_test_split(
            embeddings, labels.values, test_size=config["validation_fraction"], random_state=config["random_seed"]
        )
    else:
        train_embeddings, train_labels = embeddings, labels.values
        validation_embeddings, validation_labels = None, None

    classifier = MLPClassifier(
        input_size=embeddings.shape[1],
        output_size=len(classes),
        hidden_layer_sizes=config["hidden_layer_sizes"],
        classes=classes,
    )
    classifier.fit(train_embeddings, train_labels, validation_embeddings, validation_labels, steps=config["steps"])

    output_dir = config["outputs"] / "shallow_classifier"
    output_dir.mkdir(parents=True, exist_ok=True)
    classifier.save(output_dir / "classifier.pth")

    scores = score_query_set(classifier, config["full_embeddings_dir"])
    print(f"Scored {len(scores)} query set clips")
    for class_name in classes:
        class_scores = scores[["file", "start_time", "end_time", class_name]].rename(columns={class_name: "score"})
        ranked = class_scores.sort_values("score", ascending=False).head(config["n_results"])
        ranked.to_csv(output_dir / f"{class_name}_scores.csv", index=False)
    print(f"Wrote classifier and scores to {output_dir}")
