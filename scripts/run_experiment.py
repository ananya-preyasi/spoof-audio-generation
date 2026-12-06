#!/usr/bin/env python
"""Run the full voice-cloning + spoofing experiment from the command line.

Example:
    python scripts/run_experiment.py --voice my_voice.m4a --out outputs
"""

import argparse
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")  # save charts without needing a display
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spoof_audio.models import DEFAULT_THRESHOLD  # noqa: E402
from spoof_audio.pipeline import run  # noqa: E402
from spoof_audio.sentences import load_sentences  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", required=True, help="Reference recording (wav, mp3, m4a, ...). 10-30 s of clear speech works best.")
    p.add_argument("--sentences", help="Text file with one sentence per line (default: the 15 built-in sentences)")
    p.add_argument("--out", default="outputs", help="Output folder (default: outputs)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="ECAPA accept threshold (default: 0.25)")
    p.add_argument("--noise-factor", type=float, default=0.0, help="Std of Gaussian noise added during preprocessing, e.g. 0.002 (default: off)")
    p.add_argument("--device", choices=["cpu", "cuda"], help="Force a device (default: GPU if available)")
    p.add_argument("--no-plots", action="store_true", help="Skip saving charts")
    a = p.parse_args()

    run(
        voice_path=a.voice,
        sentences=load_sentences(a.sentences),
        out_dir=a.out,
        threshold=a.threshold,
        noise_factor=a.noise_factor,
        device=a.device,
        make_plots=not a.no_plots,
    )


if __name__ == "__main__":
    main()
