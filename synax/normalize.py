"""Turn the polytonic katharevousa of the corpus into text a TTS model can read.

shortcut: covers what the three TTS test samples need (see
docs/plans/tts-comparison.md); extend rule by rule when the full corpus is read.
"""
import re
import unicodedata
from collections import Counter

ACUTE = "́"
TO_ACUTE = {"̀", "͂"}  # grave, perispomeni
DROPPED = {"̓", "̔", "ͅ", "̓"}  # psili, dasia, ypogegrammeni, koronis

# Written without an accent in monotonic Greek. "ή" (or) is deliberately absent.
# shortcut: a word list, not syllable counting; add words as they turn up.
MONOSYLLABLES = set(
    "και το τον την της του τα τους τας τις των τη τω να δε δεν μη μην θα με σε "
    "προς εις εκ εξ εν ως γαρ μεν συν προ τι ου ουκ ουχ".split())

NUMERAL_VALUES = {
    "α": 1, "β": 2, "γ": 3, "δ": 4, "ε": 5, "ϛ": 6, "ς": 6, "ζ": 7, "η": 8, "θ": 9,
    "ι": 10, "κ": 20, "λ": 30, "μ": 40, "ν": 50, "ξ": 60, "ο": 70, "π": 80, "ϟ": 90, "ϙ": 90,
    "ρ": 100, "σ": 200, "τ": 300, "υ": 400, "φ": 500, "χ": 600, "ψ": 700, "ω": 800, "ϡ": 900,
}
SIGN = "[’'ʹ΄´᾿]"  # the numeral sign (keraia) as the site types it
LOWER = "α-ωϛϟϙϡ"
UPPER = "Α-ΩϚ"

UNITS = ["μηδέν", "ένα", "δύο", "τρία", "τέσσερα", "πέντε", "έξι", "επτά", "οκτώ", "εννέα",
         "δέκα", "έντεκα", "δώδεκα", "δεκατρία", "δεκατέσσερα", "δεκαπέντε", "δεκαέξι",
         "δεκαεπτά", "δεκαοκτώ", "δεκαεννέα"]
TENS = ["", "", "είκοσι", "τριάντα", "σαράντα", "πενήντα", "εξήντα", "εβδομήντα", "ογδόντα",
        "ενενήντα"]
HUNDREDS = ["", "εκατόν", "διακόσια", "τριακόσια", "τετρακόσια", "πεντακόσια", "εξακόσια",
            "επτακόσια", "οκτακόσια", "εννιακόσια"]
_FIRST = ["πρώτη", "δευτέρα", "τρίτη", "τετάρτη", "πέμπτη", "έκτη", "εβδόμη", "ογδόη", "ενάτη",
          "δεκάτη", "ενδεκάτη", "δωδεκάτη"]
# Feminine ordinals for the day of the month, 1-31, as the Synaxaristes reads them.
ORDINALS = ([None] + _FIRST + [f"δεκάτη {w}" for w in _FIRST[2:9]] + ["εικοστή"]
            + [f"εικοστή {w}" for w in _FIRST[:9]] + ["τριακοστή", "τριακοστή πρώτη"])

BOOKS = {"Ματθ": "Ματθαίου", "Μάρκ": "Μάρκου", "Λουκ": "Λουκά", "Ιω": "Ιωάννου"}
ABBREVIATIONS = {
    r"\bΙ\. Μονής": "Ιεράς Μονής",
    r"\bσελ\.": "σελίδα",
    r"\bυπόθ\.": "υπόθεσις",
}


def strip_accents(text):
    return unicodedata.normalize(
        "NFC", "".join(c for c in unicodedata.normalize("NFD", text) if c != ACUTE))


def monotonic(text):
    """Polytonic to monotonic: breathings and iota subscript go, every accent becomes a tonos."""
    marks = (ACUTE if c in TO_ACUTE else c
             for c in unicodedata.normalize("NFD", text) if c not in DROPPED)
    text = unicodedata.normalize("NFC", "".join(marks))

    def unaccent(match):
        word = match.group(0)
        bare = strip_accents(word)
        return bare if bare.lower() in MONOSYLLABLES else word
    return re.sub(r"[^\W\d_]+", unaccent, text)


def greek_numeral(letters):
    """Value of a Greek numeral such as 'σνα' or '͵αωλη'; None if it is not one."""
    letters = letters.lower()
    total = 0
    if letters.startswith("͵"):
        thousands = NUMERAL_VALUES.get(letters[1:2], 0)
        if not 1 <= thousands <= 9:
            return None
        total, letters = thousands * 1000, letters[2:]
    ceiling = 1000
    for letter in letters:
        value = NUMERAL_VALUES.get(letter)
        if value is None or value >= ceiling:  # hundreds, then tens, then units
            return None
        total += value
        ceiling = 10 ** (len(str(value)) - 1)
    return total or None


def spell(n):
    """A cardinal number in Greek words (neuter), 0 to 999,999."""
    if n < 20:
        return UNITS[n]
    if n < 100:
        return TENS[n // 10] + (f" {UNITS[n % 10]}" if n % 10 else "")
    if n < 1000:
        if n == 100:
            return "εκατό"
        return HUNDREDS[n // 100] + (f" {spell(n % 100)}" if n % 100 else "")
    if n >= 1_000_000:
        return str(n)
    thousands, rest = divmod(n, 1000)
    if thousands == 1:
        head = "χίλια"
    else:  # "χιλιάδες" is feminine
        head = spell(thousands)
        for neuter, feminine in (("ένα", "μία"), ("τρία", "τρεις"), ("τέσσερα", "τέσσερις")):
            head = re.sub(rf"{neuter}$", feminine, head)
        head = re.sub(r"όσια\b", "όσιες", head) + " χιλιάδες"
    return head + (f" {spell(rest)}" if rest else "")


def _numbers(text):
    def day(match):
        n = int(match.group(1))
        return ORDINALS[n] if 1 <= n <= 31 else spell(n)

    def verse(match):
        chapter = greek_numeral(match.group(2))
        if chapter is None:
            return match.group(0)
        return f"{BOOKS[match.group(1)]} {spell(chapter)}, {spell(int(match.group(3)))}"

    def capital(match):
        value = greek_numeral(match.group(1))
        return spell(value) if value else match.group(0)

    # "ΙΖ’ (17η)": the day of the month, read as an ordinal
    text = re.sub(rf"(?<!\w)[{UPPER}]+{SIGN}\s*\((\d+)[ηή]\)", day, text)
    # "σνα’ (251)": the site already gives the value, keep that
    text = re.sub(rf"(?<!\w)͵?[{LOWER}{UPPER}]+{SIGN}\s*\((\d+)\)",
                  lambda m: spell(int(m.group(1))), text)
    # "Ματθ. ιθ’ 21": chapter as a Greek numeral, verse in digits
    text = re.sub(rf"\b({'|'.join(BOOKS)})\.\s*([{LOWER}]+){SIGN}\s*(\d+)", verse, text)
    # "Βιβλίον Δ’": capitals only, because lowercase letters with an apostrophe
    # are usually elided words ("ὑπ’" would read as 480)
    text = re.sub(rf"(?<!\w)([{UPPER}]+){SIGN}(?!\w)", capital, text)
    # "17η Ιανουαρίου": a day written with digits, as a model that renders the text may write it
    text = re.sub(r"(\d+)[ηή](?!\w)", day, text)
    text = re.sub(r"(\d+)\s*[-–]\s*(\d+)", r"\1 έως \2", text)
    return re.sub(r"\d+", lambda m: spell(int(m.group(0))), text)


def plain(text):
    """Markdown and line structure to one line of prose. Leaves the words alone."""
    lines = [re.sub(r"^#+\s*", "", line).replace("✥", "").strip() for line in text.splitlines()]
    lines = [line if line[-1] in ".,;!:»)" else line + "," for line in lines if line]
    return re.sub(r",$", ".", " ".join(lines))


def accent_forms(text):
    """Where each word is stressed: the word without accents, in capitals, to its
    most common accented spelling in `text`. Feeds `spoken`."""
    seen = {}
    # count first, convert each distinct word once: the whole corpus goes through here
    words = Counter(re.findall(r"[^\W\d_]{2,}", unicodedata.normalize("NFC", text)))
    for word, count in words.items():
        word = monotonic(word)
        if not word.isupper():
            seen.setdefault(strip_accents(word).upper(), Counter())[word] += count
    return {bare: forms.most_common(1)[0][0] for bare, forms in seen.items()}


def spoken(text, accents={}):
    """The words as they are said: monotonic, numbers in words, abbreviations
    expanded, footnote markers gone. Keeps the markdown and line structure.
    `accents` (from `accent_forms`) gives ALL-CAPS names their stress back."""
    text = re.sub(r"\s*\[\d+\]", "", text)  # footnote markers such as "[1]"
    text = _numbers(monotonic(text))
    for pattern, replacement in ABBREVIATIONS.items():
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[··]", ",", text)  # ano teleia: a pause, not a full stop
    # ALL-CAPS names: lowercase so the model reads a word, not letters. Capitals
    # carry no accent; a name `accents` does not know keeps none.
    def name(match):
        word = accents.get(match.group(0)) or match.group(0).lower()
        return word[0].upper() + word[1:]
    return re.sub(rf"(?<!\w)[{UPPER}Ά-ΏΪΫ]{{2,}}(?!\w)", name, text)


def normalize(text):
    """Corpus text to TTS input: `spoken`, flattened to one line of prose."""
    return plain(spoken(text))
