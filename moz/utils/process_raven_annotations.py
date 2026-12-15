"""
Build a CSV of fixed-length clips centered on each Raven annotation (the support set).

Each row of the output is one clip (file, start_time, end_time, class) with the
clip centered on the middle of the annotation and shifted to stay inside the
audio file. The class is the species folder name of the Raven table.

Input (paths and settings in config.yaml):
    <support_set_dir>/audio_file_tables/<class>/<name>.txt   Raven selection tables (tab separated,
        columns used: "Begin Time (s)", "End Time (s)", "Begin Path")
    <support_set_dir>/audio_clips/<class>/<name>.wav          audio files, matched to each
        selection by the file name in "Begin Path"
Output:
    <support_set_dir>/annotated_clips.csv    columns: file, start_time, end_time, class
        (one row per clip; identical clips are kept once)
    <support_set_dir>/extracted_clips/<class>/<file>_<start ms>.wav    only with --create-clips

    python analysis/moz/utils/process_raven_annotations.py
    python analysis/moz/utils/process_raven_annotations.py --dry-run
    python analysis/moz/utils/process_raven_annotations.py --create-clips
    python analysis/moz/utils/process_raven_annotations.py --prefix impala --sample 10 -o /tmp/clips.csv
"""

import os, glob, time, argparse
import pandas as pd
from opensoundscape import Audio
from helpers import load_config


#----------------------------------------------------------------------
# Settings

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.yaml")

# Raven table columns used
BEGIN_COL = "Begin Time (s)"
END_COL = "End Time (s)"
PATH_COL = "Begin Path"

OUTPUT_COLS = ["file", "start_time", "end_time", "class"]


#----------------------------------------------------------------------
# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--out", type=str, default=None, help = "Path to output CSV. Default: <support_set_dir>/[prefix_]annotated_clips.csv")
    parser.add_argument("--prefix", type=str, default=None, help = "Prefix for the output file name.")
    parser.add_argument("--sample", type = int, help = "Take a smaller sample of annotations for debugging.")
    parser.add_argument("--create-clips", dest="create_clips", action="store_true", default=False, help = "Also export each clip as a wav file into <support_set_dir>/extracted_clips/<class>/.")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=False, help = "Don't export outputs.")
    return parser.parse_args()


#----------------------------------------------------------------------
# Functions

def load_raven_tables(tables_dir):
    """Read all Raven tables, adding the class (species folder) and source table name."""
    tables = []
    for table_path in sorted(glob.glob(os.path.join(tables_dir, "*", "*.txt"))):
        table = pd.read_csv(table_path, sep="\t")
        table["class"] = os.path.basename(os.path.dirname(table_path))
        table["table_name"] = os.path.basename(table_path)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def resolve_audio_path(raven_path, class_name, audio_dir):
    """Find the audio file in the class folder by the basename of the Raven 'Begin Path'.

    The original path points to the annotator's machine, and some table names differ
    from the wav they reference, so the path basename is the reliable link.
    """
    audio_path = os.path.join(audio_dir, class_name, os.path.basename(raven_path))
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found for {raven_path}: expected {audio_path}")
    return audio_path


def centered_clip_bounds(begin, end, audio_duration, clip_duration):
    """Clip bounds centered on the annotation, shifted to fit within the audio file."""
    center = (begin + end) / 2
    start = center - clip_duration / 2
    # Shift (don't truncate) at the edges so every clip keeps the full length
    start = min(start, audio_duration - clip_duration)
    start = max(start, 0.0)
    return start, min(start + clip_duration, audio_duration)


def save_clip(audio_path, start_time, end_time, class_name, clips_dir):
    """Cut [start_time, end_time] from the audio file and save it as <file>_<start ms>.wav."""
    clip = Audio.from_file(audio_path, offset=start_time, duration=end_time - start_time, load_metadata=False)
    file_stem = os.path.splitext(os.path.basename(audio_path))[0]
    clip_path = os.path.join(clips_dir, class_name, f"{file_stem}_{int(round(start_time * 1000)):07d}ms.wav")
    os.makedirs(os.path.dirname(clip_path), exist_ok=True)
    clip.save(clip_path)
    return clip_path


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    start_time_run = time.time()
    args = parse_args()
    config = load_config(CONFIG_PATH)
    input_dir = str(config["support_set_dir"])
    clip_duration = config["support_clip_duration"]

    # Load annotations from all Raven tables
    tables_dir = os.path.join(input_dir, config["raven_tables_subdir"])
    audio_dir = os.path.join(input_dir, config["support_audio_subdir"])
    annotations = load_raven_tables(tables_dir)
    print(f"Loaded {len(annotations)} annotations from {annotations['table_name'].nunique()} tables")

    # Optional subsample for debugging
    if args.sample:
        annotations = annotations.sample(n=min(args.sample, len(annotations)), random_state=0)
        print(f"Sampled {len(annotations)} annotations")

    # Link each annotation to its audio file
    annotations["file"] = [
        resolve_audio_path(raven_path, class_name, audio_dir)
        for raven_path, class_name in zip(annotations[PATH_COL], annotations["class"])
    ]

    # Get the duration of each audio file once, so clips can be kept inside the file
    audio_durations = {}
    for audio_path in annotations["file"].unique():
        audio_durations[audio_path] = Audio.from_file(audio_path, load_metadata=False).duration
    print(f"Read durations of {len(audio_durations)} audio files")

    # Build one clip centered on each annotation
    bounds = [
        centered_clip_bounds(begin, end, audio_durations[audio_path], clip_duration)
        for begin, end, audio_path in zip(annotations[BEGIN_COL], annotations[END_COL], annotations["file"])
    ]
    annotations["start_time"] = [start for start, _ in bounds]
    annotations["end_time"] = [end for _, end in bounds]
    clips = annotations[OUTPUT_COLS].drop_duplicates().sort_values(["class", "file", "start_time"]).reset_index(drop=True)

    # Annotations close to each other (or clamped to the same file edge) give identical clips; keep one
    print(f"{len(annotations) - len(clips)} duplicate clips dropped")

    # Flag clips shorter than requested (audio file shorter than the clip length)
    n_short = ((clips["end_time"] - clips["start_time"]) < clip_duration - 1e-6).sum()
    print(f"{len(clips)} clips ({clip_duration}s), {n_short} shorter than {clip_duration}s")
    print(clips["class"].value_counts().to_string())

    # Export outputs
    out_name = f"{args.prefix}_{config['annotated_clips_name']}" if args.prefix else config["annotated_clips_name"]
    out_path = args.out or os.path.join(input_dir, out_name)
    if not args.dry_run:
        clips.to_csv(out_path, index=False)
        print(f"Wrote {out_path}")
    else:
        print(f"[dry-run] Would write {len(clips)} clips to {out_path}")

    # Export audio clips (optional, after the table so the CSV is saved even if cutting fails)
    if args.create_clips:
        clips_dir = os.path.join(input_dir, config["extracted_clips_subdir"])
        if not args.dry_run:
            for audio_path, start_time, end_time, class_name in zip(clips["file"], clips["start_time"], clips["end_time"], clips["class"]):
                save_clip(audio_path, start_time, end_time, class_name, clips_dir)
            print(f"Wrote {len(clips)} audio clips to {clips_dir}")
        else:
            print(f"[dry-run] Would write {len(clips)} audio clips to {clips_dir}")

    print(f"Done in {time.time() - start_time_run:.1f}s")
