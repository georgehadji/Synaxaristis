from synax.speak import script

BR = "  \n"  # a markdown hard line break, as the scraper writes verses
RENDERED = f"""---
title: "Τίτλος"
demotic: "gemini-3.1-flash-lite"
---

# Τη αυτή ημέρα ο Όσιος Αχιλλάς εν ειρήνη τελειούται.

Ὅπλοις Ἀχιλλεὺς τὰς κάτω πορθεῖ πόλεις,{BR}Πόνοις Ἀχιλλᾶς τὴν ἄνω πλουτεῖ πόλιν.

## ΣΥΝΑΞΑΡΙΟΝ

Ο Όσιος Αχιλλάς ήταν αναχωρητής.

Η Εκκλησία τον εορτάζει κατά την παρούσα 17η Ιανουαρίου.
"""


def test_script_reads_the_title_and_the_paragraphs_only():
    assert script(RENDERED) == (
        "Τη αυτή ημέρα ο Όσιος Αχιλλάς εν ειρήνη τελειούται.\n"
        "Ο Όσιος Αχιλλάς ήταν αναχωρητής.\n"
        "Η Εκκλησία τον εορτάζει κατά την παρούσα δεκάτη εβδόμη Ιανουαρίου.\n")
