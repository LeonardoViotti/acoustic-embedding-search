"""
Export audio clips listed in an OpenSoundscape-standard CSV (columns: file, start_time, end_time) as wav files.

Each row becomes [<prefix>_]<row index>_<audio file name>_<start>-<end>.wav in the output folder. The default folder has
the same name as the input CSV (without extension), in the same parent folder.

    conda activate moz-search
    python analysis/utils/export_clips.py /path/to/clips.csv
    python analysis/utils/export_clips.py /path/to/clips.csv --pos-only --dry-run

"""

import time, argparse
from pathlib import Path

import pandas as pd
from opensoundscape import Audio


#----------------------------------------------------------------------
# Settings

# Columns the input CSV must have
CLIP_COLUMNS = ["file", "start_time", "end_time"]

# Column and values (compared as lowercase text) that mark a positive clip for --pos-only
ANNOTATION_COLUMN = "annotation"
POSITIVE_VALUES = ["1", "1.0", "yes"]

# Seed for --sample, so debugging runs are reproducible
SEED = 59


#----------------------------------------------------------------------
# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips_csv", type=str, help = "CSV of clips with columns file, start_time, end_time.")
    parser.add_argument("-o", "--out", type=str, default=None, help = "Output folder. Default: a folder named like the input CSV, in the same parent folder.")
    parser.add_argument("--prefix", type=str, default=None, help = "Prefix of the clip file names.")
    parser.add_argument("--pos-only", dest="pos_only", action="store_true", default=False, help = "Export only clips whose annotation column is 1 or yes.")
    parser.add_argument("--sample", type = int, help = "Export only a random sample of this many clips, for debugging.")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=False, help = "Don't export outputs.")
    return parser.parse_args()


#----------------------------------------------------------------------
# Functions

def clip_file_name(row_index, audio_file, start_time, end_time, name_prefix):
    """Unique, readable name for a clip. The row index avoids collisions between clips of the same file and times."""
    return f"{name_prefix}{row_index}_{Path(audio_file).stem}_{start_time:g}-{end_time:g}.wav"


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    args = parse_args()
    start_time_run = time.time()

    # Resolve paths. The output folder defaults to <csv parent>/<csv name without extension>
    clips_csv_path = Path(args.clips_csv).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve() if args.out else clips_csv_path.with_suffix("")
    name_prefix = f"{args.prefix}_" if args.prefix else ""

    # Load clips and check the format
    clips = pd.read_csv(clips_csv_path)
    missing_columns = [column for column in CLIP_COLUMNS if column not in clips.columns]
    if missing_columns:
        raise ValueError(f"{clips_csv_path.name} is missing columns {missing_columns}; expected {CLIP_COLUMNS}")

    # Keep only positive clips. Values are compared as text because the column may be read as int, float or string
    if args.pos_only:
        if ANNOTATION_COLUMN not in clips.columns:
            raise ValueError(f"--pos-only needs a '{ANNOTATION_COLUMN}' column, not found in {clips_csv_path.name}")
        is_positive = clips[ANNOTATION_COLUMN].astype(str).str.strip().str.lower().isin(POSITIVE_VALUES)
        clips = clips[is_positive]
        print(f"Kept {len(clips)} positive clips ({ANNOTATION_COLUMN} in {POSITIVE_VALUES})")

    # Take a reproducible random subset for debugging
    if args.sample:
        clips = clips.sample(n=min(args.sample, len(clips)), random_state=SEED).sort_index()
    print(f"Loaded {len(clips)} clips from {clips_csv_path.name}")

    # Load each clip from its audio file and collect it for export
    exported_clips = {}
    for row_index, row in clips.iterrows():
        start_time_clip = time.time()
        clip = Audio.from_file(row["file"], offset=row["start_time"], duration=row["end_time"] - row["start_time"], load_metadata=False)
        clip_path = out_dir / clip_file_name(row_index, row["file"], row["start_time"], row["end_time"], name_prefix)
        exported_clips[clip_path] = clip
        print(f"[{len(exported_clips)}/{len(clips)}] {clip_path.name} ({clip.duration:.2f}s) in {time.time() - start_time_clip:.2f}s")

    # Export the clips
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        for clip_path, clip in exported_clips.items():
            clip.save(str(clip_path))
        print(f"Wrote {len(exported_clips)} clips to {out_dir}")
    else:
        print(f"Dry run: would have written {len(exported_clips)} clips to {out_dir}")

    print(f"Done in {time.time() - start_time_run:.1f}s")
