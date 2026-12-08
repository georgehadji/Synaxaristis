from synax.demotic import LIMIT, MODEL, render, unknown_names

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

# Τη αυτή ημέρα μνήμη του Οσίου Αχιλλα.

Ὅπλοις Ἀχιλλεὺς τὰς κάτω πόλεις ἕλεν,{BR}Πόνοις Ἀχιλλᾶς τὴν ἄνω πόλιν ἕλε.

## ΣΥΝΑΞΑΡΙΟΝ

<Ούτος ήτο αναχωρητής εν έτει διακόσια πενήντα ένα.>
"""
    assert flagged == []
    assert len(seen) == 1  # only the paragraph reaches the model


def test_render_stresses_a_capitalised_name_from_the_file_then_from_the_corpus():
    source = SOURCE.replace("ΑΧΙΛΛΑ.", "ΑΧΙΛΛΑΣ καὶ ΗΣΑΪΑΣ.")
    assert "Οσίου Αχιλλάς και Ησαϊας." in render(source, lambda text: text)[0]
    text, _ = render(source, lambda text: text, {"ΗΣΑΪΑΣ": "Ησαΐας", "ΑΧΙΛΛΑΣ": "αχίλλας"})
    assert "Οσίου Αχιλλάς και Ησαΐας." in text  # the file's own spelling wins


def test_render_flags_a_passage_that_shrank():
    _, flagged = render(SOURCE, lambda text: "Α.")
    assert [reason for reason, _ in flagged] == ["αναλογία μήκους 0.04"]


def test_unknown_names_are_capitalised_words_the_source_does_not_have():
    source = "Εις τούτον τον Αββάν Αχιλλάν επήγε ποτέ γέρων τις εκ Βεροίας."
    result = "Σε αυτόν τον Αββά Αχιλά πήγε κάποτε ένας γέροντας από τη Βέροια. Τότε είπε."
    assert unknown_names(source, result) == ["Αχιλά"]


def test_render_flags_a_refusal_and_joins_paragraphs_the_model_adds():
    text, flagged = render(SOURCE, lambda text: "Δεν μπορώ να βοηθήσω\n\nμε αυτό που ζητάτε εδώ τώρα.")
    assert len(flagged) == 1
    assert text.count("\n\n") == SOURCE.count("\n\n") - 2  # only the two footnote blocks are gone


def test_render_splits_a_long_paragraph():
    sentence = "Οὗτος ἦτο ἀναχωρητής. "
    source = f"---\norder: 1\n---\n\n## ΛΟΓΟΣ\n\n{sentence * 100}\n"
    calls = []
    render(source, lambda text: calls.append(text) or text)
    assert len(calls) > 1 and all(len(call) <= LIMIT for call in calls)


def test_cached_asks_the_model_once_per_passage(tmp_path, monkeypatch):
    import synax.demotic as demotic
    monkeypatch.setattr(demotic, "ROOT", tmp_path)
    calls = []
    ask = demotic.cached(lambda text: calls.append(text) or text.upper(), "some/model")
    assert [ask("α"), ask("α"), ask("β")] == ["Α", "Α", "Β"]
    assert calls == ["α", "β"]
