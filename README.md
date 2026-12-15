# Embedding similarity search

Find sounds in a **query set** (the audio to search) that are similar to a **support set** (reference samples), using audio embeddings. All paths and settings are in [config.yaml](config.yaml) (global) plus one YAML per script where needed. Each script's docstring lists its exact inputs and outputs. Run the numbered scripts in order from the repository root, e.g. `python analysis/moz/0.embed.py`. The `utils/` folder has shared helpers and optional tools:

- `utils/process_raven_annotations.py`: turns the Raven selection tables of the support set into a CSV of fixed-length clips centered on each selection (`annotated_clips.csv`). Optional: `--create-clips` also saves each clip as a wav.
- `utils/make_example_training_csv.py`: makes a small example training CSV to test the shallow classifier.

Steps:

1. `0.embed.py`: cuts every query set recording into clips and embeds them (default model Perch 2, set `model` in the config, e.g. `BirdNET_V3`). One embeddings CSV per recording.
2. `1.build_search_index.py`: loads the embeddings of each deployment into an exact FAISS index, with a lookup table from index row to file and clip times.
3. `2.search_query_set.py` (`2.search_query_set.yaml`): embeds the support clips (a CSV of clips or a single audio file) and, for each one, finds the `n_results` most similar query set clips. Results go to one CSV that keeps the support clip in `support_*` columns.
4. `3.shallow_classifier.py` (`3.shallow_classifier.yaml`): trains a shallow classifier on a labelled training CSV (`file, start_time, end_time` and one 0/1 column per class) and scores every query set clip.

## Environment

The scripts need OpenSoundscape, the Bioacoustics Model Zoo, FAISS and PyYAML.

- The `opso0121-bmz0123` environment (OpenSoundscape 0.12.0, model zoo 0.12.3) can load Perch 2, but it has no FAISS, and it cannot load BirdNET v3 (`BirdNET_V3` needs model zoo >= 0.13 and OpenSoundscape 0.13.5).
- Minimal environment that runs all scripts with both Perch 2 and BirdNET v3:

```
conda create -n moz-search python=3.11
conda activate moz-search
pip install "opensoundscape==0.13.5" "bioacoustics-model-zoo[perch2]==0.14.2" faiss-cpu pyyaml
```

The model files are downloaded the first time a model is loaded.
