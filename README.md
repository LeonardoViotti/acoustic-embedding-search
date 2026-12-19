# Embedding similarity search

This is a set of tools to perform audio simmilarity search. It looks for clips in **query set** based on similarity to examples in  **support set**. Paths and settings are in YAML files in [cfg/](cfg).

## Usage

### Setting up configs

- [cfg/global.yaml](cfg/global.yaml) has file paths and settings shared by all scripts. It should be edited to contain file paths to the data to be searched (query set) and reference examples (support set).

- A separate config for searching with a `support_input_path`: a single refrence clip, or a CSV of clips with columns `file start_time, end_time` 

### Data processing steps (needs to be done only once):

- `0.embed_and_index.py`: cuts every query set recording into clips and saves float16 embeddings in HDF5 files (default model Perch 2, set `model` in the config, e.g. `BirdNET_V3`), then loads the embeddings of each deployment into an exact FAISS index, with a lookup table from index row to file and clip times. Use `--skip-embed` to only build the missing indexes from the existing embeddings.

Existing embeddings CSVs are not read or converted: rerun `0.embed_and_index.py` to generate HDF5 files. Recordings that already have embeddings are skipped, and an existing FAISS index is kept unless new recordings of its deployment were embedded in the run (then it is rebuilt). To rebuild an index otherwise (e.g. after changing `index_type`), delete its files in the `Indexes` folder and rerun.

### Search

- `1.search_query_set.py` (`cfg/global.yaml` is always loaded; pass a search config such as `cfg/search.yaml` as the argument; optional `--support-input`, `-o`, `--prefix`, `--sample`, `--dry-run`): embeds the support clips (a CSV of clips or a single audio file) and, for each one, finds the most similar query set clips (`n_results` for a single audio file, `n_results_per_clip` for each clip of a CSV). Each support clip gets its own results CSV (`file, start_time, end_time, score`).

### Shallow classifier

An alternative for when you have at least a handful of examples for the same class, would be to train a shallow classifier (see [Dumolin et al., 2025](https://arxiv.org/abs/2505.03071)) and use instead of embedding search.

- `shallow_classifier.py` trains a shallow classifier on a labelled training CSV (`file, start_time, end_time` and one 0/1 column per class) and scores every query set clip.

## Other scripts

- `utils/process_raven_annotations.py`: turns the Raven selection tables of the support set into a CSV of fixed-length clips centered on each selection (`annotated_clips.csv`). Optional: `--create-clips` also saves each clip as a wav.
- `utils/process_support_clip.py`: only for a single support audio file shorter than `clip_duration`. Reduces its noise, pads it equally on both sides with silence to `clip_duration`, adds a little white noise to the entire clip (so the padding matches the noise of the original audio) and saves `processed_<name>.wav` next to it; point `support_input_path` to that file.
- `utils/make_example_training_csv.py`: makes a small example training CSV to test the shallow classifier.


## Environment


```
conda create -n moz-search python=3.11
conda activate moz-search
pip install "opensoundscape==0.13.5" "bioacoustics-model-zoo[perch2]==0.14.2" faiss-cpu h5py pyyaml
```
