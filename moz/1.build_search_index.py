"""
Load the embeddings of each deployment into one exact (flat) FAISS index, plus a lookup table
that links each row of the index to the clip it came from.

Input (paths and settings in config.yaml):
    <full_embeddings_dir>/<deployment>/*_embeddings.csv    from 0.embed.py
Output, per deployment, in <indexes_dir>:
    <deployment>_batch_<n>.index    FAISS index (float32), one row per clip
    <deployment>_batch_<n>.csv      lookup table. Columns: row_in_index, file, start, end
        (file = full path of the recording, start and end = clip times in seconds)

Deployments that already have an index file are skipped.

    python analysis/moz/1.build_search_index.py
"""

import os
from glob import glob

import faiss
import numpy as np
import pandas as pd
from utils.helpers import load_config


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


#----------------------------------------------------------------------
# Functions

def make_index(index_type, embedding_dim):
    """Empty exact FAISS index: inner product or squared Euclidean distance."""
    if index_type == "Inner":
        return faiss.IndexFlatIP(embedding_dim)
    if index_type == "Euclidean":
        return faiss.IndexFlatL2(embedding_dim)
    raise ValueError(f"index_type must be 'Inner' or 'Euclidean', not '{index_type}'")


def build_deployment_index(embedding_csv_paths, index_type):
    """Index the clips of all embeddings CSVs of one deployment, returning (index, lookup table)."""
    embeddings = pd.concat([pd.read_csv(path) for path in embedding_csv_paths], ignore_index=True)
    embedding_values = np.ascontiguousarray(embeddings.iloc[:, 3:].values, dtype=np.float32)

    index = make_index(index_type, embedding_values.shape[1])
    index.add(embedding_values)

    lookup = pd.DataFrame({
        "row_in_index": np.arange(len(embeddings)),
        "file": embeddings["file"],
        "start": embeddings["start_time"],
        "end": embeddings["end_time"],
    })
    return index, lookup


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    config = load_config(CONFIG_PATH)
    full_embeddings_dir = config["full_embeddings_dir"]
    indexes_dir = config["indexes_dir"]
    indexes_dir.mkdir(parents=True, exist_ok=True)

    deployment_dirs = sorted(path for path in full_embeddings_dir.iterdir() if path.is_dir())
    print(f"Found {len(deployment_dirs)} deployments")

    for number, deployment_dir in enumerate(deployment_dirs):
        deployment = deployment_dir.name
        if glob(str(indexes_dir / f"{deployment}_batch_*.index")):
            print(f"Skipping {deployment}: index already exists")
            continue

        embedding_csv_paths = sorted(glob(str(deployment_dir / "*_embeddings.csv")))
        if not embedding_csv_paths:
            print(f"Skipping {deployment}: no embeddings CSVs")
            continue

        index, lookup = build_deployment_index(embedding_csv_paths, config["index_type"])
        faiss.write_index(index, str(indexes_dir / f"{deployment}_batch_{number}.index"))
        lookup.to_csv(indexes_dir / f"{deployment}_batch_{number}.csv", index=False)
        print(f"{deployment}: indexed {index.ntotal} clips from {len(embedding_csv_paths)} recordings")
