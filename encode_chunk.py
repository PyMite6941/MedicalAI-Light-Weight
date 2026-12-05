"""Encode image features in bounded time slices.

`training_fusion.py --mode train` encodes the whole dataset in one pass, which on
CPU is measured in hours. That is fine when a machine can be left alone, and a
problem when the run keeps being interrupted - a laptop lid, a reboot, a job
scheduler.

feature_cache checkpoints partial progress every 512 rows, so an interruption is
already cheap. This script makes it *deliberate*: encode for N minutes, stop
cleanly, exit 0. Run it as many times as convenient; each run picks up where the
last stopped. When the cache is complete, training skips encoding entirely and
finishes in minutes.

    python encode_chunk.py --minutes 8        # one slice
    python encode_chunk.py --status           # how far along, no work done

This changes nothing about the resulting features: the cache file and its
fingerprint are identical to a single uninterrupted pass.
"""

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import torch

import feature_cache as fc
import training_fusion as tf
from optimize import set_cpu_threads

CACHE_DIR = fc.CACHE_DIR
ENCODER_ID = "clip-vit-base-patch32"


class _TimeUp(Exception):
    """Raised to stop encoding at the time budget, not an error."""


def _paths():
    labels = json.load(open(tf.LABELS_PATH)) if os.path.exists(tf.LABELS_PATH) else tf.CANONICAL_LABELS
    dataset = tf.FusionDataset(tf.CSV_PATH, labels, mode="multilabel")
    image_paths, _, _ = tf.materialize_rows(dataset)
    return image_paths


def _cache_files(image_paths):
    key = fc._fingerprint(image_paths, ENCODER_ID)
    final = os.path.join(CACHE_DIR, f"image_{key}.pt")
    return final, final + ".partial"


def status():
    image_paths = _paths()
    final, partial = _cache_files(image_paths)
    total = len(image_paths)

    if os.path.exists(final):
        print(f"COMPLETE: {total:,} rows cached at {final}")
        print("Training will skip the encode pass entirely.")
        return 0

    done = 0
    if os.path.exists(partial):
        try:
            done = torch.load(partial, weights_only=True).shape[0]
        except Exception:
            done = 0
    pct = 100 * done / total if total else 0
    print(f"IN PROGRESS: {done:,} / {total:,} rows ({pct:.1f}%)")
    print(f"  remaining: {total - done:,} images")
    print(f"  partial:   {partial}")
    return 0


def encode(minutes):
    set_cpu_threads()
    image_paths = _paths()
    final, partial = _cache_files(image_paths)
    total = len(image_paths)

    if os.path.exists(final):
        print(f"Already complete: {total:,} rows cached. Nothing to do.")
        return 0

    started = time.time()
    budget = minutes * 60
    last_report = [0]
    # Rows already cached before this run. Rate must be measured against work
    # done in THIS slice, otherwise a resume divides the whole cache by a few
    # seconds and reports a throughput the machine never achieved.
    resumed_at = [None]

    def progress(done, count, cached=False):
        if cached:
            return
        elapsed = time.time() - started
        if resumed_at[0] is None:
            resumed_at[0] = done
        if done - last_report[0] >= 640:
            last_report[0] = done
            this_run = done - resumed_at[0]
            rate = this_run / elapsed if elapsed and this_run else 0
            eta = (count - done) / rate / 60 if rate else 0
            print(f"  {done:,}/{count:,}  ({100 * done / count:.1f}%)  "
                  f"{rate:.1f} img/s  eta {eta:.0f}m", flush=True)
        if elapsed >= budget:
            raise _TimeUp

    print(f"Encoding up to {minutes} minute(s); progress is saved every "
          f"{fc.PARTIAL_EVERY} rows.", flush=True)

    model = tf.DiagnosisFusionModel(len(tf.CANONICAL_LABELS), freeze_encoders=True).eval()
    try:
        fc.build_image_features(model, image_paths, batch_size=32,
                                encoder_id=ENCODER_ID, progress=progress)
        print(f"\nCOMPLETE: all {total:,} rows encoded.")
        print("Run training now - it will skip the encode pass.")
    except _TimeUp:
        done = 0
        if os.path.exists(partial):
            try:
                done = torch.load(partial, weights_only=True).shape[0]
            except Exception:
                done = 0
        print(f"\nTime budget reached. Saved {done:,}/{total:,} rows "
              f"({100 * done / total:.1f}%).")
        print("Re-run this script to continue from here.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--minutes", type=float, default=8,
                        help="Wall-clock budget for this slice (default: 8)")
    parser.add_argument("--status", action="store_true",
                        help="Report progress without encoding anything")
    args = parser.parse_args()
    sys.exit(status() if args.status else encode(args.minutes))
