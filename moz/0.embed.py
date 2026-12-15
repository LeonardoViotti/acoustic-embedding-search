"""
Embed the query set: cut every recording into clips and embed each clip with the embedding model.

Input (paths and settings in config.yaml):
    <query_set_dir>/<site>/<deployment>/Data/*.wav    query set recordings
Output:
    <full_embeddings_dir>/<deployment>/<recording name>.wav_embeddings.csv
        one CSV per recording, one row per clip. Columns: file (full path of the recording),
        start_time, end_time (seconds), then one column per embedding dimension (0, 1, 2, ...)
        stored as float16
    <full_embeddings_dir>/failed_files.txt    recordings that could not be embedded (one path per line)

Recordings whose embeddings CSV already exists are skipped.

    python analysis/moz/0.embed.py
"""

import os
import time
from glob import glob
from pathlib import Path

import soundfile
from utils.helpers import load_config, load_model


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


#----------------------------------------------------------------------
# Functions

def embedding_csv_path(wav_path, full_embeddings_dir):
    """Path of the embeddings CSV of a recording, inside a subfolder named after its deployment."""
    deployment = Path(wav_path).parent.parent.name
    return full_embeddings_dir / deployment / f"{Path(wav_path).name}_embeddings.csv"


def embed_recording(model, wav_path, csv_path, config):
    """Embed all clips of one recording and save them as float16 in a CSV."""
    embeddings = model.embed(
        [wav_path],
        batch_size=config["embed_batch_size"],
        num_workers=config["embed_num_workers"],
        overlap_fraction=config["overlap_fraction"],
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings.astype("float16").to_csv(csv_path)


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    start_time_run = time.time()
    config = load_config(CONFIG_PATH)
    full_embeddings_dir = config["full_embeddings_dir"]
    full_embeddings_dir.mkdir(parents=True, exist_ok=True)

    wav_paths = sorted(glob(str(config["query_set_dir"] / "*" / "*" / "Data" / "*.wav")))
    if config["subset_size"]:
        wav_paths = wav_paths[: config["subset_size"]]
    print(f"Found {len(wav_paths)} recordings to embed")

    model = load_model(config["model"])

    failed_files_path = full_embeddings_dir / "failed_files.txt"
    for wav_path in wav_paths:
        csv_path = embedding_csv_path(wav_path, full_embeddings_dir)
        if csv_path.exists():
            print(f"Skipping {Path(wav_path).name}: embeddings already exist")
            continue
        try:
            embed_recording(model, wav_path, csv_path, config)
            print(f"Embedded {Path(wav_path).name}")
        except Exception as error:
            print(f"Failed {wav_path}: {error}")
            with open(failed_files_path, "a") as log:
                log.write(f"{wav_path}\n")

    # Report on all recordings of this run (including the ones skipped because they already existed)
    total_hours = sum(soundfile.info(wav_path).duration for wav_path in wav_paths) / 3600
    total_clips = 0
    for wav_path in wav_paths:
        csv_path = embedding_csv_path(wav_path, full_embeddings_dir)
        if csv_path.exists():
            with open(csv_path) as f:
                total_clips += sum(1 for _ in f) - 1  # minus the header
    print(f"{total_hours:.2f} hours of audio, {total_clips} clips")
    print(f"Done in {time.time() - start_time_run:.1f}s")
