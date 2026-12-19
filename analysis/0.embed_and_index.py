"""
Embed the query set and build the search indexes.

Step 1, embed: cut every recording into clips and embed each clip with the embedding model.
Step 2, index: load the embeddings of each deployment into one exact (flat) FAISS index, plus a
lookup table that links each row of the index to the clip it came from.

Input (paths and settings in cfg/global.yaml):
    <query_set_dir>/<site>/<deployment>/Data/*.wav    query set recordings
Output:
    <full_embeddings_dir>/<deployment>/<recording name>.wav_embeddings.h5
        one HDF5 file per recording, with datasets file, start_time, end_time (seconds),
        and embeddings (one float16 vector per clip)
    <full_embeddings_dir>/failed_files.txt    recordings that could not be embedded (one path per line)
    Per deployment, in <indexes_dir>:
        <deployment>_batch_<n>.index    FAISS index (float32), one row per clip
        <deployment>_batch_<n>.csv      lookup table. Columns: row_in_index, file, start_time, end_time
            (file = full path of the recording, start_time and end_time = clip times in seconds)

Reruns: recordings whose embeddings HDF5 file already exists are skipped. A deployment that already
has an index is skipped, unless new recordings of that deployment were embedded in this run, in which
case its index is rebuilt.

    python analysis/0.embed_and_index.py 

"""

import argparse
import os
import time
from glob import glob
from pathlib import Path

import bioacoustics_model_zoo 
import numpy as np
import pandas as pd
import soundfile
from tqdm import tqdm
from utils.helpers import load_config, load_model, read_embedding_clips


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cfg", "global.yaml")


#----------------------------------------------------------------------
# Functions: embed

def deployment_of(wav_path):
    """Name of the deployment folder of a recording."""
    return Path(wav_path).parent.parent.name


def embedding_h5_path(wav_path, full_embeddings_dir):
    """Path of a recording's embeddings, inside a subfolder named after its deployment."""
    return full_embeddings_dir / deployment_of(wav_path) / f"{Path(wav_path).name}_embeddings.h5"


def embed_recording(model, wav_path, h5_path, config):
    """Embed all clips of one recording and save their metadata and float16 vectors."""
    embeddings = model.embed(
        [wav_path],
        batch_size=config["embed_batch_size"],
        num_workers=config["embed_num_workers"],
        overlap_fraction=config["overlap_fraction"],
    )
    clips = embeddings.index.to_frame(index=False)
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with h5py.File(h5_path, "x") as h5:
            created = True
            h5.create_dataset("file", data=clips["file"].astype(str).to_numpy(), dtype=h5py.string_dtype("utf-8"))
            h5.create_dataset("start_time", data=clips["start_time"].to_numpy())
            h5.create_dataset("end_time", data=clips["end_time"].to_numpy())
            h5.create_dataset("embeddings", data=embeddings.to_numpy(dtype="float16"))
    except Exception:
        if created:
            h5_path.unlink()
        raise


def embed_query_set(config):
    """Embed the query set recordings. Returns the deployments of this run and those with new embeddings."""
    full_embeddings_dir = config["full_embeddings_dir"]
    full_embeddings_dir.mkdir(parents=True, exist_ok=True)

    wav_paths = sorted(glob(str(config["query_set_dir"] / "*" / "*" / "Data" / "*.wav")))
    if config["subset_size"]:
        wav_paths = wav_paths[: config["subset_size"]]
    print(f"Found {len(wav_paths)} recordings to embed")

    model = load_model(config["model"])

    new_deployments = set()
    failed_files_path = full_embeddings_dir / "failed_files.txt"
    for wav_path in tqdm(wav_paths, desc="Embedding recordings", unit="recording"):
        h5_path = embedding_h5_path(wav_path, full_embeddings_dir)
        if h5_path.exists():
            continue
        try:
            embed_recording(model, wav_path, h5_path, config)
            new_deployments.add(deployment_of(wav_path))
        except Exception as error:
            tqdm.write(f"Failed {wav_path}: {error}")
            with open(failed_files_path, "a") as log:
                log.write(f"{wav_path}\n")

    # Report on all recordings of this run (including the ones skipped because they already existed)
    total_hours = sum(soundfile.info(wav_path).duration for wav_path in wav_paths) / 3600
    total_clips = 0
    for wav_path in wav_paths:
        h5_path = embedding_h5_path(wav_path, full_embeddings_dir)
        if h5_path.exists():
            with h5py.File(h5_path, "r") as h5:
                total_clips += h5["embeddings"].shape[0]
    print(f"{total_hours:.2f} hours of audio, {total_clips} clips")

    return {deployment_of(wav_path) for wav_path in wav_paths}, new_deployments


#----------------------------------------------------------------------
# Functions: index

def make_index(index_type, embedding_dim):
    """Empty exact FAISS index: inner product or squared Euclidean distance."""
    if index_type == "Inner":
        return faiss.IndexFlatIP(embedding_dim)
    if index_type == "Euclidean":
        return faiss.IndexFlatL2(embedding_dim)
    raise ValueError(f"index_type must be 'Inner' or 'Euclidean', not '{index_type}'")


def build_deployment_index(embedding_h5_paths, index_type):
    """Index one deployment's embeddings, returning (index, lookup table)."""
    index = None
    clip_tables = []
    for path in embedding_h5_paths:
        with h5py.File(path, "r") as h5:
            clips = read_embedding_clips(h5)
            embedding_values = np.ascontiguousarray(h5["embeddings"][:], dtype=np.float32)
        if len(clips) != len(embedding_values):
            raise ValueError(f"{path}: clip metadata and embedding counts differ")
        if index is None:
            index = make_index(index_type, embedding_values.shape[1])
        elif index.d != embedding_values.shape[1]:
            raise ValueError(f"{path}: embedding dimensions differ within deployment")
        index.add(embedding_values)
        clip_tables.append(clips)

    lookup = pd.concat(clip_tables, ignore_index=True)
    lookup.insert(0, "row_in_index", np.arange(len(lookup)))
    return index, lookup


def build_indexes(config, deployments, rebuild_deployments):
    """Build the index of each deployment. Existing ones are kept, except for rebuild_deployments."""
    full_embeddings_dir = config["full_embeddings_dir"]
    indexes_dir = config["indexes_dir"]
    indexes_dir.mkdir(parents=True, exist_ok=True)

    # The batch number is the position among all deployment folders, so it does not depend on the subset
    deployment_dirs = sorted(path for path in full_embeddings_dir.iterdir() if path.is_dir())
    print(f"Found {len(deployment_dirs)} deployments")

    for number, deployment_dir in enumerate(deployment_dirs):
        deployment = deployment_dir.name
        if deployment not in deployments:
            continue

        old_files = glob(str(indexes_dir / f"{deployment}_batch_*.index")) + glob(str(indexes_dir / f"{deployment}_batch_*.csv"))
        if old_files and deployment not in rebuild_deployments:
            print(f"Skipping {deployment}: index already exists")
            continue

        embedding_h5_paths = sorted(glob(str(deployment_dir / "*_embeddings.h5")))
        if not embedding_h5_paths:
            print(f"Skipping {deployment}: no embeddings HDF5 files")
            continue

        index, lookup = build_deployment_index(embedding_h5_paths, config["index_type"])
        for old_file in old_files:
            os.remove(old_file)
        faiss.write_index(index, str(indexes_dir / f"{deployment}_batch_{number}.index"))
        lookup.to_csv(indexes_dir / f"{deployment}_batch_{number}.csv", index=False)
        print(f"{deployment}: indexed {index.ntotal} clips from {len(embedding_h5_paths)} recordings")


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed the query set and build the search indexes.")
    parser.add_argument("--skip-embed", action="store_true", help="only build the missing indexes from the existing embeddings")
    args = parser.parse_args()

    start_time_run = time.time()
    config = load_config(CONFIG_PATH)

    if args.skip_embed:
        config["full_embeddings_dir"].mkdir(parents=True, exist_ok=True)
        deployments = {path.name for path in config["full_embeddings_dir"].iterdir() if path.is_dir()}
        new_deployments = set()
    else:
        deployments, new_deployments = embed_query_set(config)

    build_indexes(config, deployments, new_deployments)
    print(f"Done in {time.time() - start_time_run:.1f}s")
