"""Split text for models that can only read a short passage per call.

Imported by the runner scripts in this folder (a script's folder is on sys.path).
"""
import re


def chunks(text, limit):
    """Whole sentences packed up to `limit` characters. A sentence longer than
    that is cut at its commas; a clause longer still stays whole."""
    pieces = []
    for sentence in re.split(r"(?<=[.;!»])\s+", text):
        pieces += re.split(r"(?<=,)\s+", sentence) if len(sentence) > limit else [sentence]
    packed = [""]
    for piece in pieces:
        if packed[-1] and len(packed[-1]) + len(piece) >= limit:
            packed.append("")
        packed[-1] = f"{packed[-1]} {piece}".strip()
    return packed


if __name__ == "__main__":  # self-check: python synax/runners/chunks.py
    assert chunks("Ένα. Δύο. Τρία.", 100) == ["Ένα. Δύο. Τρία."]
    assert chunks("Ένα. Δύο. Τρία.", 10) == ["Ένα. Δύο.", "Τρία."]
    assert chunks("ένα δύο, τρία τέσσερα, πέντε.", 12) == ["ένα δύο,", "τρία τέσσερα,", "πέντε."]
    print("ok")
