"""Module 4B: classify audio files as REAL or FAKE (cloned/synthetic) with the trained models."""
import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from src import config
from src.model_hub import Detector


def collect_files(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*")
                                if f.is_file() and f.suffix.lower() in config.AUDIO_EXTENSIONS))
        else:
            files.append(p)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect cloned / synthetic voices in audio files")
    parser.add_argument("paths", nargs="+", help="audio file(s) and/or folder(s)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="decision threshold on P(fake); lower = stricter (catches more fakes)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    args = parser.parse_args()

    files = collect_files(args.paths)
    if not files:
        print("No audio files found.")
        sys.exit(1)

    detector = Detector(threshold=args.threshold)
    outputs, errors = [], 0
    for f in files:
        try:
            outputs.append(detector.predict(f))
        except Exception as exc:
            errors += 1
            outputs.append({"file": str(f), "error": str(exc)})

    if args.json:
        print(json.dumps(outputs, indent=2))
    else:
        for r in outputs:
            print(f"\n{r['file']}")
            if "error" in r:
                print(f"  ERROR: {r['error']}")
                continue
            s = r["scores"]
            label = "FAKE (cloned/synthetic voice)" if r["verdict"] == "FAKE" else "REAL (human voice)"
            print(f"  verdict      : {label}  | confidence {r['confidence'] * 100:.1f}%")
            print(f"  P(fake)      : ensemble {s['ensemble']:.3f} | svm {s['svm']:.3f} | "
                  f"cnn {s['cnn']:.3f} | random forest {s['random_forest']:.3f}")
            print(f"  svm and cnn agree: {'yes' if r['models_agree'] else 'NO - treat result as uncertain'}")
            for note in r["notes"]:
                print(f"  note         : {note}")

    sys.exit(2 if errors else 0)


if __name__ == "__main__":
    main()