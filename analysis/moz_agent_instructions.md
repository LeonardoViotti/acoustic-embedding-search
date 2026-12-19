# Instructions: embedding similarity search scripts

> **Draft.** Items marked `[PLACEHOLDER: ...]` are not decided yet and must be filled in before the agent starts. Do not guess values for them.

## Goal

Draft scripts to run embedding similarity search based on reference samples (the **support set**) against a **query set** in a particular folder. Follow the example notebooks, with this structure:

| New script | Based on example notebook | What it does |
|---|---|---|
| `0.embed.py` | `A_Get_embeddings.ipynb` | Turn the query set into clips and embed them with a specific model, e.g. Perch 2 |
| `1.build_search_index.py` | `B_Compress_embeddings.ipynb` | Load the embeddings into FAISS (Facebook AI Similarity Search) index files |
| `2.search_query_set.py` | `C_Query_embeddings.ipynb` | Embed the support set and search the query set with each support sample |
| `3.shallow_classifier.py` | (none) | Train a shallow classifier, following https://opensoundscape.org/en/latest/tutorials/transfer_learning.html |

Also create:

- **Config files (YAML):** `cfg/global.yaml` (global), `cfg/search.yaml`, and `analysis/shallow-classifier/shallow_classifier.yaml`. See "Config files".
- **`README.md`:** see "README".

This is a prototype. Keep every script as simple as the task allows.

## Terms used in these instructions

- **Support set:** the reference samples. These are recordings with Raven selection tables, where each selection marks one example of the target sound. The example notebooks call these "queries" or "templates".
- **Query set:** the audio to be searched. The example notebooks call this the "dataset" or "audio dataset".
- **Clip:** a fixed-length window of audio, with the length the embedding model expects.
- **Embedding:** the vector the model outputs for one clip.
- **Score:** the similarity between a support set embedding and a query set clip embedding.

In FAISS, the vector you search *with* is called the "query". In these scripts, the vectors we search *with* come from the **support set**, and the vectors being searched are the **query set**. Use the terms "support" and "query" as defined here in all variable names, comments and outputs, including where the example notebooks use different names.

## Folders

The query set and output paths go in the global `cfg/global.yaml`. The support set paths go in `cfg/search.yaml`.

- Support set recordings: `[PLACEHOLDER: path]`
- Support set Raven selection tables: `[PLACEHOLDER: path]`
- How each Raven table is matched to its recording: `[PLACEHOLDER: e.g. same file name, the "Begin Path" column, or a CSV listing pairs]`
- Query set: `[PLACEHOLDER: path]`
  - The example notebooks assume the folder structure `<query set>/<SD card folder containing "SD">/Data/*.wav`, with one subfolder per SD card. Folder structure of this query set: `[PLACEHOLDER: same as the example, or describe]`
- Outputs: `[PLACEHOLDER: path]`. Use the same output folders as the example README: `Full_embeddings`, `Indexes`, `Distances`.

## General rules

- **Readability:** make the code as human readable as possible. Follow the code-style skill: `[PLACEHOLDER: attach skill]`.
- **Example notebooks:** follow `A_Get_embeddings.ipynb`, `B_Compress_embeddings.ipynb`, `C_Query_embeddings.ipynb` and `README.txt`, except where these instructions say otherwise. If you find another conflict, stop and ask before continuing.
- **Known issues:** do not copy the problems listed in "Known issues in the example notebooks" below.
- **Running code:** run a minimal example to debug only, on a small subset of files (the examples use `subset_wavs` for this). Do not run the scripts on the full data. Do not analyze or interpret results. Only report whether each script ran, and any errors.
- **Library interface:** use the lower-level OpenSoundscape tools: the Bioacoustics Model Zoo (`bioacoustics_model_zoo`) for the embedding model and `opensoundscape.ml.shallow_classifier` for the classifier. Do not use the SongSpace class, even though the transfer learning tutorial recommends it.
- **Check the installed library, not memory:** check function names, parameters and return types against the installed versions of OpenSoundscape, the Bioacoustics Model Zoo and FAISS.
  - The example notebooks were written for OpenSoundscape 0.10.0. The transfer learning tutorial is for 0.13.0. The examples refer to a `Packages_versions.yml` environment file: `[PLACEHOLDER: provide the file, or state which versions to use]`.
  - The examples load `bmz.BirdNET()`, `bmz.HawkEars()` or `bmz.Perch()`. Confirm that Perch 2 is available in the installed model zoo. If it is not, stop and ask.
- **Model settings:** read the clip duration and sample rate from the model object. Do not hard-code them. The example `C_Query_embeddings.ipynb` hard-codes `clip_len`.
- **Settings in config files:** read paths and settings from YAML config files (see "Config files"), not from variables inside the scripts. Set the path to the config file at the top of each script.
- **Docstrings:** start each script with a docstring that states its input and output explicitly: which files and folders it reads and writes, their format, and, for CSVs, their columns. The "Input" and "Output" lines in each script specification below list what each docstring must cover.

## Config files

Read the YAML files with `yaml.safe_load` (PyYAML). Add a short comment above each setting in the YAML files explaining what it does.

- **`cfg/global.yaml` (global):** project file paths. It is read by `0.embed.py` and `1.build_search_index.py`. It contains:
  - The query set folder.
  - The output folders: `Full_embeddings`, `Indexes`, `Distances`.
- **`cfg/search.yaml`:** settings for `2.search_query_set.py`, including the support set paths.
- **`analysis/shallow-classifier/shallow_classifier.yaml`:** settings for `shallow_classifier.py`, including the input CSV path.
- **Settings for `0.embed.py` and `1.build_search_index.py`** (model, clip overlap, subset size, index type): `[PLACEHOLDER: put them in the global config, or in their own config files]`
- **Shared paths and settings:** `2.search_query_set.py` and `3.shallow_classifier.py` need paths that are in the global config (`Full_embeddings`, `Indexes`, `Distances`). `2.search_query_set.py` also needs the index type used in `1.build_search_index.py`. `[PLACEHOLDER: these scripts also read the global config, or repeat these values in their own config files]`

## README

Create a very simple `README.md`, with a sentence or two per step explaining the whole process.

## Script specifications

### `0.embed.py` (based on `A_Get_embeddings.ipynb`)

Turn the query set into clips and embed them with the embedding model (default: Perch 2).

- **Input:** the query set recordings (`.wav`) and `cfg/global.yaml`.
- **Output:** one embeddings CSV per recording in `Full_embeddings` (columns: `file`, `start_time`, `end_time`, then one column per embedding dimension), and `failed_files.txt`.

- **Saving:** follow the example. Write one embeddings CSV per recording, named `<recording name>_embeddings.csv`, inside a subfolder per SD card, in `Full_embeddings`. Each row is one clip, with `file`, `start_time` and `end_time` columns followed by the embedding values, stored as `float16`.
- **Clip overlap:** set in the config. Default: no overlap (back-to-back clips), which is what the example does. Check the parameter name for overlap in the installed `embed` method.
- **Reruns:** skip recordings whose embeddings CSV already exists. Log files that fail to `failed_files.txt`. Both follow the example.
- **Recording lengths:** the example removes every recording whose file size differs from the first one, because `C_Query_embeddings.ipynb` assumes all recordings have the same length. Do not remove recordings. Instead, `1.build_search_index.py` and `2.search_query_set.py` use each clip's own `start_time` and `end_time` (see "Known issues").
- **Report:** print the total hours of audio and the total number of clips.

### `1.build_search_index.py` (based on `B_Compress_embeddings.ipynb`)

For each SD card folder in `Full_embeddings`, load all the embeddings CSVs into one FAISS index file. Then write a lookup table that links each row of the index to the clip it came from.

- **Input:** the embeddings CSVs in `Full_embeddings` and `cfg/global.yaml`.
- **Output:** per SD card, one `.index` file and one lookup table CSV (columns: `row_in_index`, `file`, `start`, `end`) in `Indexes`.

- **Index type:** set in the config, as the example sets it in a variable:
  - `"Inner"` uses `faiss.IndexFlatIP` (inner product).
  - `"Euclidean"` uses `faiss.IndexFlatL2` (squared Euclidean distance).
  - Default: `"Inner"`.
- **These are exact (flat) indexes.** They store every embedding at full `float32` precision and compare against all of them in a search. Do not describe this step as compression in names or comments.
- **Index file:** one `<SD card folder>_batch_<n>.index` file per SD card, as in the example.
- **Lookup table:** one `<SD card folder>_batch_<n>.csv` per SD card.
  - Change from the example: instead of one row per recording with cumulative lengths, write one row per clip, with columns `row_in_index, file, start, end`.
  - `row_in_index` is the row number in the FAISS index.
  - `file`, `start` and `end` come from that clip's row in the embeddings CSV.
  - This way, search results can be looked up directly, with no arithmetic.
- **Reruns:** skip SD card folders whose index file already exists. Check this per folder, before reading any of that folder's files (see "Known issues").

### `2.search_query_set.py` (based on `C_Query_embeddings.ipynb`)

Embed the support set and search the query set with one support sample at a time.

- **Input:** the support set recordings and Raven selection tables, the `.index` files and lookup table CSVs in `Indexes`, and `cfg/search.yaml`.
- **Output:** one ranked CSV per support sample in `Distances` (columns: `file`, `start`, `end`, `score`).

1. **Read selections:** read the Raven selection tables, e.g. with `opensoundscape.annotations.BoxedAnnotations.from_raven_files`.
2. **Make clips:** for each selection, make one clip centered on the selection. Do not use the example's approach of embedding a whole template file and keeping only its first clip.
   - The clip center is the midpoint of the selection's begin and end times.
   - If the clip would extend past the start or end of the recording, shift it to stay inside the recording, and print a note.
   - If the selection is longer than the clip, print a note.
3. **Embed:** embed each support clip with the same model and settings as `0.embed.py`.
4. **Search:** use the FAISS index files from `1.build_search_index.py`. Search each SD card's index with one support sample at a time. Do not combine support samples.
5. **Map results back:** map each result to its clip using the lookup table's `row_in_index` column.
6. **Write results:** write one ranked CSV per support sample to `Distances`, with columns `file, start, end, score`.
   - **Sorting:** sort from most to least similar.
     - For `"Inner"`, a higher score is more similar.
     - For `"Euclidean"`, a lower score is more similar.
     - Read the index type from the same setting used in `1.build_search_index.py`.
   - **Number of rows per CSV:** set in the config, as `top_n` in the example (which sets it to 1000).
   - **Output file name:** identify the support sample, e.g. its source recording and selection number.
   - **Full results per SD card:** the example also saves every clip's score per SD card in `Distances/by_card`. `[PLACEHOLDER: keep this output or not]`

### `3.shallow_classifier.py`

Train a shallow classifier on query set embeddings, using labels from an input CSV. How the CSV is created is out of scope for now.

- **Input:** the labels CSV, the embeddings CSVs in `Full_embeddings`, and `analysis/shallow-classifier/shallow_classifier.yaml`.
- **Output:** `[PLACEHOLDER: see "Output" below]`

- **Reference:** use https://opensoundscape.org/en/latest/tutorials/transfer_learning.html. Use the `MLPClassifier` and `fit` functions from `opensoundscape.ml.shallow_classifier`.
- **Input CSV columns:** `[PLACEHOLDER: e.g. file, start, end, one column per label]`
- **Embeddings:** look up each row's embedding in the embeddings CSVs from `0.embed.py`, matching on file, start time and end time. List any rows that have no match, and do not train on them.
- **Classifier settings:**
  - Hidden layers: `[PLACEHOLDER: e.g. none, i.e. a linear classifier]`
  - Train/validation split: `[PLACEHOLDER]`
  - Number of training steps: `[PLACEHOLDER]`
- **Output:** `[PLACEHOLDER: e.g. save the classifier only, or also score the query set and write a ranked CSV with columns file, start, end, score]`

## Known issues in the example notebooks

Do not copy these into the new scripts.

1. **Wrong recording assigned to some results** (`C_Query_embeddings.ipynb`, `map_positions_to_audio`).
   - The function uses `np.searchsorted(cumulative_lengths, positions, side='left')`.
   - With 0-based row positions, the first clip of every recording after the first is assigned to the previous recording. For example, with 60 clips per recording, row 60 is mapped to recording 1 instead of recording 2.
   - The per-clip lookup table in `1.build_search_index.py` avoids this.
2. **Clip times computed from a fixed recording length** (`C_Query_embeddings.ipynb`, `make_df`).
   - The clip number is computed from `pam_len // clip_len`, which only works if every recording has the same length and there is no clip overlap.
   - This is why `A_Get_embeddings.ipynb` removes recordings of different sizes.
   - Use each clip's stored `start` and `end` instead.
3. **Sort direction ignores the index type** (`C_Query_embeddings.ipynb`).
   - `nlargest(top_n, 'distance')` is correct for `"Inner"`. For `"Euclidean"` it returns the least similar clips.
   - The `Closest` option keeps the minimum score per recording, which is the least similar clip for `"Inner"`.
4. **Rerun check inside the loop** (`B_Compress_embeddings.ipynb`).
   - The check for an existing index happens per file inside the loop. On a rerun, skipped files leave the lists with different lengths, causing the `ValueError` noted at the end of the notebook.
   - The index file name is taken from the last file's folder.
5. **Repeated setting** (`C_Query_embeddings.ipynb`): `top_n` is set twice, to 100 and then 1000.
