"""Stage 03: read the demotic text of each entry aloud with OmniVoice.

Usage (from the project root):
    python -m synax.speak --only min-ianouarios/ianouariou-17h
    python -m synax.speak                        # every rendered day; skips files already read
    python -m synax.speak --voice anagnostis     # a clip of your own in cache/voices/

Reads stages/02_demotic/output/el, writes the same tree under stages/03_tts/output/el:
for every entry the text exactly as it is read (.txt) and the audio (.wav).
"""
import argparse
import subprocess
import sys
from pathlib import Path

from synax.normalize import normalize
from synax.tts import reference

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "stages" / "02_demotic" / "output" / "el"
OUT = ROOT / "stages" / "03_tts" / "output" / "el"
RUNNER = ROOT / "synax" / "runners" / "omnivoice_run.py"


def script(text):
    """One rendered file to what is read aloud: the title and the paragraphs, one
    per line. The section headings and the verses under the title are left out."""
    body = text.split("---\n", 2)[2]
    lines = []
    in_head = True  # the title and its verses, before the first section heading
    for block in body.strip().split("\n\n"):
        if block.startswith("##"):
            in_head = False
        elif not (in_head and "  \n" in block):  # the iambic verses stay in katharevousa
            lines.append(normalize(block))
    return "\n".join(lines) + "\n"


def speak_day(day, voice):
    """Read every file of one day that has no audio yet. Returns how many were read."""
    texts = []
    # shortest first: the short entries can be heard while a long life is still being read
    for source in sorted((SOURCE / day).glob("*.md"), key=lambda path: path.stat().st_size):
        target = OUT / day / source.with_suffix(".txt").name
        if target.with_suffix(".wav").exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(script(source.read_text("utf-8")), "utf-8")
        texts.append(str(target))
    if texts:  # one call for the whole day, so the model loads once
        subprocess.run(["uv", "run", str(RUNNER), "--ref", str(reference(voice)), *texts],
                       check=True)
    return len(texts)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="one day, e.g. min-ianouarios/ianouariou-17h")
    parser.add_argument("--voice", default="kostas",
                        help="name of a clip in cache/voices/ (without .wav) to clone")
    args = parser.parse_args()
    days = [args.only.strip("/")] if args.only else sorted(
        path.relative_to(SOURCE).as_posix() for path in SOURCE.glob("*/*") if path.is_dir())
    failed = []
    for n, day in enumerate(days, 1):
        try:
            files = speak_day(day, args.voice)
        except Exception as error:  # one bad day must not stop a multi-day run
            failed.append(day)
            print(f"[{n}/{len(days)}] FAILED {day}: {error}", flush=True)
            continue
        print(f"[{n}/{len(days)}] {day}: {files} files", flush=True)
    print(f"done: {len(days) - len(failed)} days, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
