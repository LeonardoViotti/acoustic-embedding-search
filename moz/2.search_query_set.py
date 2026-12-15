"""
Search the query set with each support clip: find the n_results most similar query set clips.

The support clips come either from a CSV of clips or from a single audio file (all its clips).
Each support clip is embedded with the same model as the query set and searched on its own,
in the FAISS index of each deployment. The best n_results over all deployments are kept.

Input (paths and settings in config.yaml and 2.search_query_set.yaml):
    support_input_path    a CSV with columns file (full path), start_time, end_time and optional
                          extra columns (e.g. class), or a single audio file
    <indexes_dir>/<deployment>_batch_<n>.index and .csv    from 1.build_search_index.py
Output:
    <distances_dir>/<support input name>_search_results.csv
        one row per (support clip, similar query set clip), ranked from most to least similar
        within each support clip. Columns: support_file, support_start_time, support_end_time,
        any extra support columns with a "support_" prefix (e.g. support_class),
        file, start, end (the query set clip), score
        (Inner: higher = more similar. Euclidean: lower = more similar)

    python analysis/moz/2.search_query_set.py
"""

import os
from glob import glob
from pathlib import Path

import bioacoustics_model_zoo  # noqa: F401  Must be imported before faiss, otherwise loading the model crashes (segfault)
import faiss
import numpy as np
import pandas as pd
from utils.helpers import load_config, load_model


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
SEARCH_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "2.search_query_set.yaml")


#----------------------------------------------------------------------
# Functions

def embed_support_clips(model, support_input_path, config):
    """Embed the support clips. Returns (support clip table, embeddings as float32 array), one row per clip."""
    embed_args = dict(batch_size=config["embed_batch_size"], num_workers=config["embed_num_workers"])

    if support_input_path.suffix.lower() == ".csv":
        support_clips = pd.read_csv(support_input_path)
        clip_index = pd.MultiIndex.from_frame(support_clips[["file", "start_time", "end_time"]])
        embeddings = model.embed(pd.DataFrame(index=clip_index), **embed_args)
    else:
        embeddings = model.embed([str(support_input_path)], overlap_fraction=config["overlap_fraction"], **embed_args)
        support_clips = embeddings.index.to_frame(index=False)

    clip_durations = support_clips["end_time"] - support_clips["start_time"]
    if abs(clip_durations.mean() - model.sample_duration) > 1e-3:
        print(f"WARNING: support clips are {clip_durations.mean():.2f}s long on average, "
              f"but the model clip length is {model.sample_duration}s")
    return support_clips, embeddings.values.astype(np.float32)


def load_indexes(indexes_dir):
    """Read every deployment's FAISS index with its lookup table (indexed by row_in_index)."""
    indexes = []
    for index_path in sorted(glob(str(indexes_dir / "*.index"))):
        index = faiss.read_index(index_path)
        lookup = pd.read_csv(Path(index_path).with_suffix(".csv")).set_index("row_in_index")
        indexes.append((index, lookup))
    return indexes


def search_one_support_clip(support_embedding, indexes, n_results, index_type):
    """The n_results most similar query set clips (file, start, end, score) over all deployments."""
    hits = []
    for index, lookup in indexes:
        scores, rows_in_index = index.search(support_embedding[None, :], min(n_results, index.ntotal))
        deployment_hits = lookup.loc[rows_in_index[0], ["file", "start", "end"]].reset_index(drop=True)
        deployment_hits["score"] = scores[0]
        hits.append(deployment_hits)
    lower_is_more_similar = index_type == "Euclidean"
    return pd.concat(hits).sort_values("score", ascending=lower_is_more_similar).head(n_results)


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    config = load_config(CONFIG_PATH, SEARCH_CONFIG_PATH)
    support_input_path = config["support_input_path"]

    indexes = load_indexes(config["indexes_dir"])
    print(f"Loaded {len(indexes)} indexes with {sum(index.ntotal for index, _ in indexes)} query set clips")

    model = load_model(config["model"])
    support_clips, support_embeddings = embed_support_clips(model, support_input_path, config)
    print(f"Embedded {len(support_clips)} support clips")
    if any(index.d != support_embeddings.shape[1] for index, _ in indexes):
        raise ValueError("Support embeddings and index embeddings differ in size: they must come from the same model")

    # One search per support clip, keeping the support clip's columns next to each result
    support_info = support_clips.add_prefix("support_")
    results = []
    for support_row, support_embedding in zip(support_info.itertuples(index=False), support_embeddings):
        hits = search_one_support_clip(support_embedding, indexes, config["n_results"], config["index_type"])
        for column, value in reversed(list(zip(support_info.columns, support_row))):
            hits.insert(0, column, value)
        results.append(hits)
    results = pd.concat(results, ignore_index=True)

    config["distances_dir"].mkdir(parents=True, exist_ok=True)
    out_path = config["distances_dir"] / f"{support_input_path.stem}_search_results.csv"
    results.to_csv(out_path, index=False)
    print(f"Wrote {len(results)} rows to {out_path}")
