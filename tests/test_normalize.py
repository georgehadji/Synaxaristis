import pytest

from synax.normalize import (accent_forms, greek_numeral, monotonic, normalize, plain, spell,
                             spoken)


def test_monotonic_drops_breathings_and_unaccents_monosyllables():
    assert monotonic("Τῇ αὐτῇ ἡμέρᾳ ὁ Ὅσιος καὶ θεοφόρος πατὴρ ἡμῶν") == \
        "Τη αυτή ημέρα ο Όσιος και θεοφόρος πατήρ ημών"
    assert monotonic("ἢ ὡραῖα ἐνδύματα") == "ή ωραία ενδύματα"  # "ή" keeps its accent


@pytest.mark.parametrize("letters, value", [
    ("σνα", 251), ("͵αωλη", 1838), ("ιθ", 19), ("ΙΖ", 17), ("ΜΕ", 45), ("ΙϚ", 16),
    ("κατ", None), ("αλλ", None), ("δι", None), ("αα", None),
])
def test_greek_numeral(letters, value):
    assert greek_numeral(letters) == value


@pytest.mark.parametrize("n, words", [
    (0, "μηδέν"), (21, "είκοσι ένα"), (100, "εκατό"), (101, "εκατόν ένα"),
    (251, "διακόσια πενήντα ένα"), (1000, "χίλια"),
    (1838, "χίλια οκτακόσια τριάντα οκτώ"), (3000, "τρεις χιλιάδες"),
    (21000, "είκοσι μία χιλιάδες"), (200000, "διακόσιες χιλιάδες"),
])
def test_spell(n, words):
    assert spell(n) == words


@pytest.mark.parametrize("source, spoken", [
    ("ἐν ἔτει σνα’ (251).", "εν έτει διακόσια πενήντα ένα."),
    ("ἐν ἔτει ͵αωλη’ (1838).", "εν έτει χίλια οκτακόσια τριάντα οκτώ."),
    ("Τῇ ΙΖ’ (17ῃ) τοῦ αὐτοῦ μηνὸς.", "Τη δεκάτη εβδόμη του αυτού μηνός."),
    ("ἀκολούθει μοι». (Ματθ. ιθ’ 21).", "ακολούθει μοι». (Ματθαίου δεκαεννέα, είκοσι ένα)."),
    ("τῶν ἐτῶν 1794-1838,", "των ετών χίλια επτακόσια ενενήντα τέσσερα έως χίλια οκτακόσια"
                            " τριάντα οκτώ."),
    ("Βιβλίον Δ’, ὑποθέσει Δ’.", "Βιβλίον τέσσερα, υποθέσει τέσσερα."),
    ("ἔκρυψε κατ’ οἰκονομίαν.", "έκρυψε κατ’ οικονομίαν."),  # elision is not a numeral
    ("ΑΧΙΛΛΑΣ ὁ Ὅσιος.", "Αχιλλας ο Όσιος."),
    ("ἀπεκρίθη· «Συγχώρησόν μοι».", "απεκρίθη, «Συγχώρησόν μοι»."),
])
def test_normalize(source, spoken):
    assert normalize(source) == spoken


def test_plain_joins_verse_lines_with_pauses():
    assert plain("# Τίτλος.\n\nΓεώργιος γεωργήσας  \nΞένον στάχυν") == \
        "Τίτλος. Γεώργιος γεωργήσας, Ξένον στάχυν."


def test_spoken_stresses_capitalised_names_it_is_given():
    accents = accent_forms("Ὁ Ἀχιλλᾶς καὶ οἱ μάρτυρες, ὁ Ἀχιλλᾶς.")
    assert accents["ΑΧΙΛΛΑΣ"] == "Αχιλλάς"
    assert spoken("ΑΧΙΛΛΑΣ καὶ ΜΑΡΤΥΡΕΣ καὶ ΑΓΝΩΣΤΟΣ.", accents) == "Αχιλλάς και Μάρτυρες και Αγνωστος."


def test_a_day_written_with_digits_is_read_as_an_ordinal():
    assert normalize("κατά την παρούσα 17η Ιανουαρίου.") == "κατά την παρούσα δεκάτη εβδόμη Ιανουαρίου."
