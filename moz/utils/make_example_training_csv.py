"""
Make a small example training CSV for 3.shallow_classifier.py, only to test that script.

Positives: the first n_positives rows of the clips CSV made by utils/process_raven_annotations.py,
with one 0/1 column per class. Negatives: n_negatives random clips of the query set (read from the
embeddings CSVs made by 0.embed.py), labelled 0 in every class. Query set clips are only assumed to
be negatives; they are not checked.

Input (paths in ../config.yaml):
    --clips-csv    columns: file, start_time, end_time, class
        (default: <support_set_dir>/annotated_clips.csv)
    <full_embeddings_dir>/<deployment>/*_embeddings.csv    only the file, start_time, end_time columns are read
Output:
    --out    columns: file, start_time, end_time, then one 0/1 column per class
        (default: <support_set_dir>/example_training_clips.csv)

    python analysis/moz/utils/make_example_training_csv.py
    python analysis/moz/utils/make_example_training_csv.py --n-positives 5 --n-negatives 5
"""

import argparse
import os
from glob import glob

import pandas as pd

from helpers import load_config


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")

CLIP_COLUMNS = ["file", "start_time", "end_time"]


#----------------------------------------------------------------------
# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips-csv", type=str, default=None, help="Input CSV of positive clips. Default: <support_set_dir>/annotated_clips.csv")
    parser.add_argument("--out", type=str, default=None, help="Output CSV. Default: <support_set_dir>/example_training_clips.csv")
    parser.add_argument("--n-positives", type=int, default=5, help="Number of positive clips, taken from the first rows of the clips CSV.")
    parser.add_argument("--n-negatives", type=int, default=5, help="Number of random query set clips used as negatives.")
    return parser.parse_args()


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    args = parse_args()
    config = load_config(CONFIG_PATH)
    clips_csv = args.clips_csv or config["support_set_dir"] / config["annotated_clips_name"]
    out_path = args.out or config["support_set_dir"] / "example_training_clips.csv"

    # Positives: one 0/1 column per class
    positives = pd.read_csv(clips_csv).head(args.n_positives)
    positive_labels = pd.get_dummies(positives["class"]).astype(int)
    positives = pd.concat([positives[CLIP_COLUMNS], positive_labels], axis=1)

    # Negatives: random query set clips with 0 in every class
    embedding_csv_paths = sorted(glob(str(config["full_embeddings_dir"] / "*" / "*_embeddings.csv")))
    query_clips = pd.concat([pd.read_csv(path, usecols=CLIP_COLUMNS) for path in embedding_csv_paths], ignore_index=True)
    negatives = query_clips.sample(n=args.n_negatives, random_state=0)
    for class_name in positive_labels.columns:
        negatives[class_name] = 0

    training = pd.concat([positives, negatives], ignore_index=True)
    training.to_csv(out_path, index=False)
    print(f"Wrote {len(positives)} positive and {len(negatives)} negative clips to {out_path}")
