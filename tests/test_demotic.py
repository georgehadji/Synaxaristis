from synax.demotic import LIMIT, MODEL, render

BR = "  \n"  # a markdown hard line break, as the scraper writes verses
SOURCE = f"""---
title: "Τίτλος"
order: 2
---

# Τῇ αὐτῇ ἡμέρᾳ μνήμη τοῦ Ὁσίου ΑΧΙΛΛΑ.

Ὅπλοις Ἀχιλλεὺς τὰς κάτω πόλεις ἕλεν,{BR}Πόνοις Ἀχιλλᾶς τὴν ἄνω πόλιν ἕλε.

## ΣΥΝΑΞΑΡΙΟΝ

Οὗτος ἦτο ἀναχωρητὴς [1] ἐν ἔτει σνα’ (251).

Ὑποσημειώσεις

[1] Βλέπε «Εὐεργετινός», σελ. 146.
"""


def test_render_keeps_structure_and_verses_and_renders_the_rest():
    seen = []

    def ask(text):
        seen.append(text)
        return f"<{text}>"

    text, flagged = render(SOURCE, ask)
    assert text == f"""---
title: "Τίτλος"
order: 2
demotic: "{MODEL}"
---

# <Τη αυτή ημέρα μνήμη του Οσίου Αχιλλα.>

Ὅπλοις Ἀχιλλεὺς τὰς κάτω πόλεις ἕλεν,{BR}Πόνοις Ἀχιλλᾶς τὴν ἄνω πόλιν ἕλε.

## ΣΥΝΑΞΑΡΙΟΝ

<Ούτος ήτο αναχωρητής εν έτει διακόσια πενήντα ένα.>
"""
    assert flagged == []
    assert len(seen) == 2  # the heading and the verses never reach the model


def test_render_flags_a_passage_that_shrank():
    _, flagged = render(SOURCE, lambda text: "Α.")
    assert [ratio for ratio, _ in flagged] == [0.05, 0.04]


def test_render_flags_a_refusal_and_joins_paragraphs_the_model_adds():
    text, flagged = render(SOURCE, lambda text: "Δεν μπορώ να βοηθήσω\n\nμε αυτό που ζητάτε εδώ τώρα.")
    assert len(flagged) == 2
    assert text.count("\n\n") == SOURCE.count("\n\n") - 2  # only the two footnote blocks are gone


def test_render_splits_a_long_paragraph():
    sentence = "Οὗτος ἦτο ἀναχωρητής. "
    source = f"---\norder: 1\n---\n\n## ΛΟΓΟΣ\n\n{sentence * 100}\n"
    calls = []
    render(source, lambda text: calls.append(text) or text)
    assert len(calls) > 1 and all(len(call) <= LIMIT for call in calls)
