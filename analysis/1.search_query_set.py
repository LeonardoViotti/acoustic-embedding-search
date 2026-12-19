"""
Search the query set with each support clip: find the most similar query set clips.

The support clips come either from a CSV of clips or from a single audio file that is one clip
(at most clip_duration long: a shorter file is always padded to clip_duration with noise, and the
padded clip is exported as a sanity check).
Each support clip is embedded with the same model as the query set and searched on its own,
in the FAISS index of each deployment. The best clips over all deployments are kept: n_results
for a single audio file, n_results_per_clip for each clip of a CSV.

Input: a config file (the only required argument), added on top of cfg/global.yaml, which is always loaded.
Its values override the global ones. It sets support_input_path, n_results, n_results_per_clip and name
(the start of the output names; null = the name of the support file or CSV, without extension).
Output: one CSV per support clip. Each row is a query set clip, ranked from most to least similar.
Columns: file (full path of the recording), start_time, end_time (seconds), score
(Inner: higher = more similar. Euclidean: lower = more similar)
    single audio file:  <outputs>/<prefix>_<name>_search_results.csv
                        <outputs>/<prefix>_processed_<support file name>.wav (only if the file was padded)
    CSV of clips:       <outputs>/<prefix>_<name>_search_results/[<class>/]<recording name>_<start ms>ms.csv
                        (the <class> subfolder is used if the CSV has a class column)
    <prefix>_ is omitted without --prefix.

    conda activate moz-search
    python analysis/1.search_query_set.py cfg/search-test-impala.yaml
"""

import time, os, argparse, tempfile
from glob import glob
from pathlib import Path

import bioacoustics_model_zoo  # noqa: F401  Must be imported before faiss, otherwise loading the model crashes (segfault)
import faiss
import numpy as np
import pandas as pd
import soundfile as sf
from opensoundscape import Audio
from utils.helpers import load_config, load_model, pad_with_noise


#----------------------------------------------------------------------
# Settings

# Global config, always loaded first. The config argument is layered on top of it
GLOBAL_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cfg", "global.yaml")

# Loudness of the white noise added to a padded support clip
NOISE_DBFS = -50

# Seed of the --sample draw
seed = 59


#----------------------------------------------------------------------
# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help = "YAML config file of this search. Overrides cfg/global.yaml, which is always loaded.")
    parser.add_argument("--support-input", dest="support_input", type=str, default=None, help = "CSV of support clips or a single audio file. Overrides support_input_path of the config.")
    parser.add_argument("-o", "--out", type=str, default=None, help = "Output folder. Overrides outputs of the config.")
    parser.add_argument("--prefix", type=str, default=None, help = "Prefix of the output names.")
    parser.add_argument("--sample", type = int, help = "Take a random sample of N support clips for debugging.")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=False, help = "Don't export outputs.")
    return parser.parse_args()


#----------------------------------------------------------------------
# Functions

def embed_support_clips(model, support_input_path, config, sample=None):
    """Embed the support clips. Returns (support clip table, embeddings as float32 array, padded clip or None).

    A single audio file shorter than clip_duration is always padded first (see pad_with_noise); the
    padded clip is returned so it can be exported as a sanity check."""
    embed_args = dict(batch_size=config["embed_batch_size"], num_workers=config["embed_num_workers"])
    clip_duration = config["clip_duration"]
    padded_clip = None

    if support_input_path.suffix.lower() == ".csv":
        support_clips = pd.read_csv(support_input_path)
        if sample is not None:
            support_clips = support_clips.sample(min(sample, len(support_clips)), random_state=seed).reset_index(drop=True)
        clip_index = pd.MultiIndex.from_frame(support_clips[["file", "start_time", "end_time"]])
        embeddings = model.embed(pd.DataFrame(index=clip_index), **embed_args)
    else:
        if not support_input_path.exists():
            raise FileNotFoundError(f"support_input_path does not exist: {support_input_path}")
        clip = Audio.from_file(str(support_input_path), load_metadata=False)
        assert clip.duration < clip_duration + 1e-2, (
            f"Support audio file is {clip.duration:.2f}s long, but clip_duration is {clip_duration}s: it can only be shorter")

        # The model embeds files, so the padded clip goes through a temporary file
        embed_path = support_input_path
        with tempfile.TemporaryDirectory() as tmp_dir:
            if clip.duration < clip_duration - 1e-2:
                padded_clip = pad_with_noise(clip, clip_duration, NOISE_DBFS)
                embed_path = Path(tmp_dir) / support_input_path.name
                padded_clip.save(str(embed_path))
                print(f"Padded the support clip from {clip.duration:.2f}s to {padded_clip.duration:.2f}s")
            duration = sf.info(str(embed_path)).duration
            support_clips = pd.DataFrame({"file": [str(embed_path)], "start_time": [0.0], "end_time": [duration]})
            clip_index = pd.MultiIndex.from_frame(support_clips)
            embeddings = model.embed(pd.DataFrame(index=clip_index), **embed_args)
        support_clips["file"] = str(support_input_path)

    clip_durations = support_clips["end_time"] - support_clips["start_time"]
    if abs(clip_durations.mean() - model.sample_duration) > 1e-3:
        print(f"WARNING: support clips are {clip_durations.mean():.2f}s long on average, "
              f"but the model clip length is {model.sample_duration}s")
    return support_clips, embeddings.values.astype(np.float32), padded_clip


def load_indexes(indexes_dir):
    """Read every deployment's FAISS index with its lookup table (indexed by row_in_index)."""
    indexes = []
    for index_path in sorted(glob(str(indexes_dir / "*.index"))):
        index = faiss.read_index(index_path)
        lookup = pd.read_csv(Path(index_path).with_suffix(".csv")).set_index("row_in_index")
        if "start_time" not in lookup.columns:
            raise ValueError(f"{Path(index_path).name}: lookup table has the old start/end columns; rename them to start_time/end_time or rebuild with 0.embed_and_index.py")
        indexes.append((index, lookup))
    return indexes


def search_one_support_clip(support_embedding, indexes, n_keep, search_index_type):
    """The n_keep most similar query set clips (file, start_time, end_time, score) over all deployments."""
    hits = []
    for index, lookup in indexes:
        scores, rows_in_index = index.search(support_embedding[None, :], min(n_keep, index.ntotal))
        deployment_hits = lookup.loc[rows_in_index[0], ["file", "start_time", "end_time"]].reset_index(drop=True)
        deployment_hits["score"] = scores[0]
        hits.append(deployment_hits)
    lower_is_more_similar = search_index_type == "Euclidean"
    return pd.concat(hits).sort_values("score", ascending=lower_is_more_similar).head(n_keep)


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    args = parse_args()
    start_time_run = time.time()

    # Load the global config, then the search config on top. Command-line arguments override both
    config = load_config(GLOBAL_CONFIG_PATH, args.config)
    support_input_path = Path(args.support_input).expanduser().resolve() if args.support_input else config["support_input_path"]
    out_dir = Path(args.out).expanduser().resolve() if args.out else config["outputs"]
    name_prefix = f"{args.prefix}_" if args.prefix else ""
    search_name = config.get("name") or support_input_path.stem

    # Load the FAISS indexes of the query set
    indexes = load_indexes(config["indexes_dir"])
    print(f"Loaded {len(indexes)} indexes with {sum(index.ntotal for index, _ in indexes)} query set clips")

    # Embed the support clips with the same model as the query set
    model = load_model(config["model"])
    support_clips, support_embeddings, padded_clip = embed_support_clips(model, support_input_path, config, args.sample)
    print(f"Embedded {len(support_clips)} support clips")
    if any(index.d != support_embeddings.shape[1] for index, _ in indexes):
        raise ValueError("Support embeddings and index embeddings differ in size: they must come from the same model")

    is_csv = support_input_path.suffix.lower() == ".csv"
    n_keep = config["n_results_per_clip"] if is_csv else config["n_results"]
    print(f"Keeping the {n_keep} most similar query set clips for each support clip")

    # One search per support clip, with the path of its results CSV
    if is_csv:
        results_dir = out_dir / f"{name_prefix}{search_name}_search_results"
    else:
        results_dir = out_dir
    search_results = []
    for support_clip, support_embedding in zip(support_clips.to_dict("records"), support_embeddings):
        hits = search_one_support_clip(support_embedding, indexes, n_keep, config["index_type"])
        if is_csv:
            clip_dir = results_dir / str(support_clip["class"]) if "class" in support_clip else results_dir
            clip_name = f"{Path(support_clip['file']).stem}_{round(support_clip['start_time'] * 1000):07d}ms.csv"
        else:
            clip_dir, clip_name = results_dir, f"{name_prefix}{search_name}_search_results.csv"
        search_results.append((hits, clip_dir / clip_name))

    # Export one results CSV per support clip, and the padded support clip as a sanity check
    padded_path = out_dir / f"{name_prefix}processed_{support_input_path.name}"
    if not args.dry_run:
        for hits, results_path in search_results:
            results_path.parent.mkdir(parents=True, exist_ok=True)
            hits.to_csv(results_path, index=False)
        print(f"Wrote {len(search_results)} results CSVs of {n_keep} rows to {results_dir}")
        if padded_clip is not None:
            padded_clip.save(str(padded_path))
            print(f"Wrote the padded support clip {padded_path}")
    else:
        print(f"Dry run: would have written {len(search_results)} results CSVs of {n_keep} rows to {results_dir}, e.g. {search_results[0][1]}")
        if padded_clip is not None:
            print(f"Dry run: would have written the padded support clip {padded_path}")

    print(f"Done in {time.time() - start_time_run:.1f}s")
