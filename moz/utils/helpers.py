"""Helpers shared by the scripts in analysis/moz: reading YAML configs and loading the embedding model."""

from pathlib import Path

import yaml


def load_config(*config_paths):
    """Read one or more YAML files into one dict (later files override earlier ones).

    Values of keys ending in "_dir" or "_path" are turned into absolute Paths, relative to
    the folder of the YAML file they are written in.
    """
    config = {}
    for config_path in config_paths:
        config_path = Path(config_path).resolve()
        with open(config_path) as f:
            file_config = yaml.safe_load(f)
        for key, value in file_config.items():
            if key.endswith(("_dir", "_path")) and value is not None:
                value = (config_path.parent / value).resolve()
            config[key] = value
    return config


def load_model(model_name):
    """Load a Bioacoustics Model Zoo model by class name (e.g. "Perch2") and print its clip settings."""
    import bioacoustics_model_zoo as bmz

    if not hasattr(bmz, model_name):
        raise ValueError(f"'{model_name}' is not in the installed Bioacoustics Model Zoo")
    model = getattr(bmz, model_name)()
    print(f"Model {model_name}: clip length {model.sample_duration}s, sample rate {model.preprocessor.sample_rate} Hz")
    return model
