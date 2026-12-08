"""Stage 02: render the katharevousa of the scraped corpus in demotic Greek,
with Gemini Flash (needs GEMINI_API_KEY in .env) or, with --model, the Krikri
model running locally under Ollama.

Usage (from the project root):
    python -m synax.demotic --only min-ianouarios/ianouariou-17h
    python -m synax.demotic                      # every day; skips files already done
    python -m synax.demotic --model ilsp/llama-krikri-8b-instruct   # with `ollama serve` running

Reads stages/01_scrape/output/el, writes the same tree under stages/02_demotic/output/el.
"""
import argparse
import functools
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from synax.normalize import accent_forms, monotonic, spoken, strip_accents
from synax.runners.chunks import chunks

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "stages" / "01_scrape" / "output" / "el"
OUT = ROOT / "stages" / "02_demotic" / "output"
MODEL = "gemini-3.1-flash-lite"  # the default: free tier of the Gemini API, two seconds a request
BEST = "gemini-3.8-flash"  # the most faithful on the test samples, but 20 free requests a day
KRIKRI = "ilsp/llama-krikri-8b-instruct"  # local under Ollama, no limits, but it alters and invents
LIMIT = 1200  # characters per request; the model drifts from the source on longer passages
RATIO = (0.6, 1.6)  # rendered length / source length outside this means text was lost or invented
REFUSAL = "Δεν μπορώ να βοηθήσω"  # the model answering as a chat assistant instead of rendering
DIALYTIKA = str.maketrans("ϊϋ", "ιυ")
# Stems of common church words whose stem changes with the case (Πατήρ / Πατρός / Πατέρας):
# never names the model made up.
IRREGULAR = {"πατερ", "πνευμ", "πνευματ", "μεγ", "μεγαλ"}

SYSTEM = (
    "Είσαι φιλόλογος. Αποδίδεις εκκλησιαστικά κείμενα της καθαρεύουσας σε απλή, φυσική "
    "νεοελληνική δημοτική.\n"
    "- Κρατάς όλο το νόημα και όλες τις λεπτομέρειες, πρόταση προς πρόταση. Δεν προσθέτεις, "
    "δεν παραλείπεις και δεν σχολιάζεις τίποτα.\n"
    "- Τα ονόματα προσώπων και τόπων και οι εκκλησιαστικοί όροι (Όσιος, Άγιος, Αββάς, Σκήτη, "
    "Μάρτυρας) μένουν όπως είναι.\n"
    "- Δεν προσθέτεις τίτλους ή προσδιορισμούς (Όσιος, Άγιος, Μέγας) που δεν έχει το κείμενο και "
    "δεν αφαιρείς όσους έχει.\n"
    "- Αμετάβλητο αφήνεις μόνο ένα χωρίο της Αγίας Γραφής, δηλαδή λόγια σε εισαγωγικά που "
    "ακολουθούνται αμέσως από παραπομπή σε παρένθεση, όπως (Ματθαίου δεκαεννέα, είκοσι ένα). "
    "Όλα τα άλλα λόγια σε εισαγωγικά, όπως οι διάλογοι, τα αποδίδεις κανονικά στη δημοτική.\n"
    "- Γράφεις σε μονοτονικό. Απαντάς μόνο με το αποδοσμένο κείμενο."
)


def _key():
    """GEMINI_API_KEY from the environment or from .env in the project root."""
    if "GEMINI_API_KEY" in os.environ:
        return os.environ["GEMINI_API_KEY"]
    for line in (ROOT / ".env").read_text("utf-8-sig").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("GEMINI_API_KEY is not set: put it in .env in the project root")


def gemini(text, model=MODEL):
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {"temperature": 0},
    }).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    for attempt in range(6):
        # the key goes in a header, never in the URL, so it cannot end up in a log
        request = urllib.request.Request(
            url, body, {"Content-Type": "application/json", "x-goog-api-key": _key()})
        try:
            with urllib.request.urlopen(request, timeout=300) as reply:
                parts = json.load(reply)["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts).strip()
        except urllib.error.HTTPError as error:
            message = error.read().decode("utf-8", "replace")
            daily = "per day" in message  # waiting does not help: the quota returns tomorrow
            if error.code not in (429, 500, 503) or daily or attempt == 5:
                quota = re.search(r"Quota exceeded for metric: \S+ limit: \d+", message)
                raise RuntimeError(f"HTTP {error.code}: {quota.group(0) if quota else message[:200]}")
            time.sleep(30 * (attempt + 1))  # overload and per-minute limits pass


def krikri(text):
    body = json.dumps({
        "model": KRIKRI, "stream": False, "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
    }).encode()
    request = urllib.request.Request("http://localhost:11434/api/chat", body,
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as reply:
        return json.load(reply)["message"]["content"].strip()


def unknown_names(source, result):
    """Capitalised words inside a sentence of `result` whose stem no word of
    `source` has: names the model misspelt or made up.
    shortcut: the stem is the word minus its ending, so a name whose stem changes
    with the case (Πατέρας / Πατρός) is flagged too; a lemmatizer would fix that."""
    def stem(word):
        bare = strip_accents(word).lower().translate(DIALYTIKA)
        return re.sub(r"[αεηιουω]+[ςν]?$", "", bare) or bare
    stems = {stem(word) for word in re.findall(r"[^\W\d_]+", source)} | IRREGULAR
    names = re.findall(r"(?<=[α-ωά-ώ,] )[Α-ΩΆ-Ώ][α-ωά-ώϊϋΐΰ]{3,}", result)
    return sorted({name for name in names if stem(name) not in stems})


@functools.cache
def corpus_accents():
    """Stress of every word in the corpus, for names a file writes only in capitals."""
    return accent_forms("\n".join(path.read_text("utf-8") for path in SOURCE.rglob("*.md")))


MODELS = {MODEL: gemini, BEST: functools.partial(gemini, model=BEST), KRIKRI: krikri}


def cached(ask, model):
    """`ask`, keeping every answer in cache/demotic/: a run that stops at a daily
    quota loses nothing, and the next run continues where it stopped."""
    def asked(text):
        name = hashlib.sha1((SYSTEM + text).encode()).hexdigest()
        path = ROOT / "cache" / "demotic" / model.replace("/", "_") / f"{name}.txt"
        if not path.exists():
            answer = ask(text)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(answer, "utf-8")
        return path.read_text("utf-8")
    return asked


def render(text, ask=None, accents={}, model=MODEL):
    """One scraped file to its demotic version. Returns (text, flagged), where
    flagged lists (reason, start of the source passage) for every suspect passage.
    `accents` is the fallback for names the file itself never writes with an accent."""
    ask = ask or cached(MODELS[model], model)
    _, front, body = text.split("---\n", 2)
    accents = accents | accent_forms(body)  # the file's own spelling of a name wins
    flagged = []

    def passage(source):
        source = spoken(source, accents)
        for limit in (LIMIT, LIMIT // 3):  # a suspect result is tried once more in smaller pieces
            # split() also undoes paragraph breaks the model adds, which would shift the structure
            result = " ".join(" ".join(ask(chunk).split()) for chunk in chunks(source, limit))
            ratio = len(result) / len(source)
            if RATIO[0] <= ratio <= RATIO[1] and REFUSAL not in result:
                break
        else:
            flagged.append((f"αναλογία μήκους {ratio:.2f}", source[:60]))
        if names := unknown_names(source, result):
            flagged.append((f"όνομα που δεν υπάρχει στο πρωτότυπο: {', '.join(names)}", source[:60]))
        return result

    blocks = []
    in_head = True  # the title and its verses, before the first section heading
    for block in body.strip().split("\n\n"):
        # footnotes ("Ὑποσημειώσεις", then "[1] Βλέπε ...") are not read aloud
        if monotonic(block).strip() == "Υποσημειώσεις" or re.match(r"\[\d+\]", block):
            continue
        if block.startswith("##"):  # section heading: ΣΥΝΑΞΑΡΙΟΝ, ΛΟΓΟΣ, ΣΗΜΕΙΩΣΙΣ
            in_head = False
        elif block.startswith("# "):
            # not rendered: on a line this short the model invents text and changes the name
            block = "# " + spoken(block[2:], accents)
        elif not (in_head and "  \n" in block):  # the iambic verses stay as they are
            block = passage(block)
        blocks.append(block)
    return f'---\n{front}demotic: "{model}"\n---\n\n' + "\n\n".join(blocks) + "\n", flagged


def render_day(day, model=MODEL):
    """Render every file of one day that is not done yet. Returns (files, flagged passages)."""
    files = flags = 0
    for source in sorted((SOURCE / day).glob("*.md")):
        target = OUT / "el" / day / source.name
        if target.exists():
            continue
        text, flagged = render(source.read_text("utf-8"), accents=corpus_accents(), model=model)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, "utf-8")
        if flagged:
            with open(OUT / "review.md", "a", encoding="utf-8") as review:
                for reason, start in flagged:
                    review.write(f"- `el/{day}/{source.name}` {reason}: {start}…\n")
        files += 1
        flags += len(flagged)
        print(f"  {source.name}: {len(text)} chars, {len(flagged)} flagged", flush=True)
    return files, flags


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="one day, e.g. min-ianouarios/ianouariou-17h")
    parser.add_argument("--model", choices=MODELS, default=MODEL)
    args = parser.parse_args()
    days = [args.only.strip("/")] if args.only else sorted(
        path.relative_to(SOURCE).as_posix() for path in SOURCE.glob("*/*") if path.is_dir())
    failed = []
    for n, day in enumerate(days, 1):
        try:
            files, flags = render_day(day, args.model)
        except Exception as error:  # one bad day must not stop a multi-day run
            failed.append(day)
            print(f"[{n}/{len(days)}] FAILED {day}: {error}", flush=True)
            continue
        print(f"[{n}/{len(days)}] {day}: {files} files, {flags} flagged", flush=True)
    print(f"done: {len(days) - len(failed)} days, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
