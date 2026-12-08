"""Read the test samples with each TTS provider, for the comparison in
docs/plans/tts-comparison.md.

Usage (from the project root):
    python -m synax.tts_compare --providers pocket

Each sample is read twice: A is the polytonic text as scraped, B is normalized.
Existing audio is not generated again.
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

from synax.normalize import normalize, plain
from synax.tts import PROVIDERS

ROOT = Path(__file__).resolve().parent.parent
COMPARE = ROOT / "experiments" / "tts-compare"
FORMS = {"A": plain, "B": normalize}


def audio_seconds(path):
    try:
        with wave.open(str(path)) as audio:
            return round(audio.getnframes() / audio.getframerate(), 2)
    except (wave.Error, EOFError):  # e.g. float WAV, which the wave module cannot read
        return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--providers", nargs="+", default=list(PROVIDERS), choices=list(PROVIDERS))
    parser.add_argument("--forms", nargs="+", default=list(FORMS), choices=list(FORMS))
    parser.add_argument("--voice", help="name of a clip in cache/voices/ (without .wav) to "
                        "clone instead of each provider's default voice")
    parser.add_argument("--samples", type=Path, default=COMPARE / "samples")
    parser.add_argument("--out", type=Path, default=COMPARE / "output")
    args = parser.parse_args()

    results_file = args.out / "results.json"
    results = json.loads(results_file.read_text("utf-8")) if results_file.exists() else []
    done = {row["file"] for row in results if not row["error"]}
    results = [row for row in results if not row["error"]]  # failed files are tried again
    failed = 0
    for name in args.providers:
        synthesize, voice = PROVIDERS[name]
        voice = args.voice or voice
        for sample in sorted(args.samples.glob("*.txt")):
            for form in args.forms:
                prepare = FORMS[form]
                target = args.out / "audio" / f"{name}-{voice}" / f"{sample.stem}-{form}.wav"
                file = target.relative_to(args.out).as_posix()
                if file in done and target.exists():
                    continue
                text = prepare(sample.read_text("utf-8"))
                target.parent.mkdir(parents=True, exist_ok=True)
                row = {"provider": name, "voice": voice, "sample": sample.stem, "form": form,
                       "file": file, "chars": len(text), "audio_seconds": None,
                       "synth_seconds": None, "error": None}
                started = time.perf_counter()
                try:
                    synthesize(text, voice, target)
                    row["synth_seconds"] = round(time.perf_counter() - started, 2)
                    row["audio_seconds"] = audio_seconds(target)
                except Exception as error:  # one failing model must not stop the others
                    detail = getattr(error, "stderr", None) or str(error)
                    row["error"] = detail.strip()[-500:]
                    failed += 1
                results.append(row)
                results_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
                print(f"{file}: " + (f"FAILED {row['error'][-200:]}" if row["error"] else
                      f"{row['audio_seconds']}s audio in {row['synth_seconds']}s"), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
