"""Helpers shared by the scripts in analysis/: reading YAML configs, loading the embedding model and padding short clips."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from opensoundscape import Audio


def pad_with_noise(clip, clip_duration, noise_dbfs):
    """Reduce the noise of the clip, extend it to clip_duration seconds with the same amount of
    silence on each side, then add white noise (loudness noise_dbfs) to the entire clip."""
    n_missing = round(clip_duration * clip.sample_rate) - len(clip.samples)
    n_before = n_missing // 2
    n_after = n_missing - n_before
    clean = clip.reduce_noise({"stationary": True})
    samples = np.concatenate([np.zeros(n_before), clean.samples, np.zeros(n_after)])
    noise = Audio.noise(duration=len(samples) / clip.sample_rate, sample_rate=clip.sample_rate, color="white", dBFS=noise_dbfs)
    return Audio(samples=samples + noise.samples[: len(samples)], sample_rate=clip.sample_rate)


def read_embedding_clips(h5):
    """Read clip metadata from an open embeddings HDF5 file."""
    return pd.DataFrame({
        "file": h5["file"].asstr()[:],
        "start_time": h5["start_time"][:],
        "end_time": h5["end_time"][:],
    })


def load_config(*config_paths):
    """Read one or more YAML files into one dict (later files override earlier ones).

    Values of keys ending in "_dir" or "_path", and the key "outputs", are turned into absolute
    Paths, relative to the folder of the YAML file they are written in.

    embeddings_dir (default, if null: <query_set_dir>/embeddings) gets the derived keys
    full_embeddings_dir and indexes_dir (subfolders Full_embeddings and Indexes).
    outputs, the folder of the results of 2.search_query_set.py and 3.shallow_classifier.py,
    defaults, if null, to <embeddings_dir>/Distances.
    """
    config = {}
    for config_path in config_paths:
        config_path = Path(config_path).resolve()
        with open(config_path) as f:
            file_config = yaml.safe_load(f)
        for key, value in file_config.items():
            if (key.endswith(("_dir", "_path")) or key == "outputs") and value is not None:
                value = (config_path.parent / value).resolve()
            config[key] = value

    if config.get("query_set_dir") is not None:
        if config.get("embeddings_dir") is None:
            config["embeddings_dir"] = config["query_set_dir"] / "embeddings"
        config["full_embeddings_dir"] = config["embeddings_dir"] / "Full_embeddings"
        config["indexes_dir"] = config["embeddings_dir"] / "Indexes"
        if config.get("outputs") is None:
            config["outputs"] = config["embeddings_dir"] / "Distances"
    return config


def load_model(model_name):
    """Load a Bioacoustics Model Zoo model by class name (e.g. "Perch2") and print its clip settings."""
    import bioacoustics_model_zoo as bmz

    if not hasattr(bmz, model_name):
        raise ValueError(f"'{model_name}' is not in the installed Bioacoustics Model Zoo")
    model = getattr(bmz, model_name)()
    print(f"Model {model_name}: clip length {model.sample_duration}s, sample rate {model.preprocessor.sample_rate} Hz")
    return model
