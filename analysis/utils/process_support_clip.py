"""
Pad a support audio clip that is shorter than clip_duration, so 2.search_query_set.py accepts it.

The noise of the clip is first reduced, then the clip is extended equally on both sides with
silence, and finally a little white noise is added to the entire clip. This way the padding has
the same amount of noise as the original audio, with no clear break at its edges. Use it only for
a single audio file shorter than clip_duration; longer or equal clips are left as they are.

Input: a config file (the only required argument), added on top of cfg/global.yaml, which is always
loaded. Its values override the global ones. It sets:
    support_input_path    a single audio file shorter than clip_duration seconds (clip_duration is in cfg/global.yaml)
Output:
    [<prefix>_]processed_<support file name>.wav    exactly clip_duration seconds long, in --out (default: next to the input file).
        Set support_input_path to it in the config.

    conda activate moz-search
    python analysis/utils/process_support_clip.py cfg/search-test-impala.yaml
"""

import os, time, argparse
from pathlib import Path

from opensoundscape import Audio
from helpers import load_config, pad_with_noise


#----------------------------------------------------------------------
# Settings

# Global config, always loaded first. The config argument is layered on top of it
GLOBAL_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cfg", "global.yaml")

# Loudness of the white noise added to the entire clip
NOISE_DBFS = -50


#----------------------------------------------------------------------
# Arguments

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help = "YAML config file. Overrides cfg/global.yaml, which is always loaded.")
    parser.add_argument("--support-input", dest="support_input", type=str, default=None, help = "Audio file to pad. Overrides support_input_path of the config.")
    parser.add_argument("-o", "--out", type=str, default=None, help = "Output folder. Default: the folder of the input file.")
    parser.add_argument("--prefix", type=str, default=None, help = "Prefix of the output name.")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=False, help = "Don't export outputs.")
    return parser.parse_args()


#----------------------------------------------------------------------
# Functions


#----------------------------------------------------------------------
# Main

if __name__ == "__main__":
    args = parse_args()
    start_time_run = time.time()

    # Load the global config, then the given config on top. Command-line arguments override both
    config = load_config(GLOBAL_CONFIG_PATH, args.config)
    support_input_path = Path(args.support_input).expanduser().resolve() if args.support_input else config["support_input_path"]
    clip_duration = config["clip_duration"]
    out_dir = Path(args.out).expanduser().resolve() if args.out else support_input_path.parent
    name_prefix = f"{args.prefix}_" if args.prefix else ""

    if support_input_path.suffix.lower() == ".csv":
        raise ValueError("support input is a CSV of clips; this script only pads a single audio file")

    # Pad the clip to clip_duration
    clip = Audio.from_file(str(support_input_path), load_metadata=False)
    if clip.duration >= clip_duration - 1e-2:
        print(f"{support_input_path.name} is {clip.duration:.2f}s long, not shorter than clip_duration ({clip_duration}s): nothing to do")
        raise SystemExit

    padded = pad_with_noise(clip, clip_duration, NOISE_DBFS)
    padded_path = out_dir / f"{name_prefix}processed_{support_input_path.name}"
    print(f"Padded {support_input_path.name} from {clip.duration:.2f}s to {padded.duration:.2f}s")

    # Export the padded clip
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        padded.save(str(padded_path))
        print(f"Wrote {padded_path}")
    else:
        print(f"Dry run: would have written {padded_path}")

    print(f"Done in {time.time() - start_time_run:.1f}s")
