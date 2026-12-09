# synax — ο κώδικας

Ένα module ανά δουλειά. Όλα τρέχουν από τη ρίζα του project με `python -m synax.<module>`.

| Αρχείο | Δουλειά | Διαβάζει | Γράφει |
|---|---|---|---|
| `scrape.py` | στάδιο 01 | msoe.gr, `cache/html` | `stages/01_scrape/output/el/` |
| `demotic.py` | στάδιο 02 | `stages/01_scrape/output/el/`, Gemini API (κλειδί στο `.env`) ή Ollama στο `localhost:11434` | `stages/02_demotic/output/` |
| `normalize.py` | κείμενο σε μορφή που διαβάζει μοντέλο φωνής | συμβολοσειρά | συμβολοσειρά |
| `tts.py` | ένα `synthesize(text, voice, out_path)` ανά μοντέλο, στο `PROVIDERS` | `cache/voices`, `cache/f5-greek` | ένα `.wav` |
| `speak.py` | στάδιο 03: το κείμενο που διαβάζεται και η κλήση του OmniVoice ανά ημέρα | `stages/02_demotic/output/` | `stages/03_tts/output/` |
| `tts_compare.py` | η δοκιμή σύγκρισης | `experiments/tts-compare/samples/` | `experiments/tts-compare/output/` |
| `runners/` | scripts που τρέχουν με `uv run` σε δικό τους περιβάλλον | ορίσματα γραμμής εντολών | ένα `.wav` |

## Κανόνες
- Κάθε μοντέλο φωνής τρέχει ως υποδιεργασία (`uvx` ή `uv run`), γιατί τα μοντέλα θέλουν
  διαφορετικές εκδόσεις του torch. Η κάρτα RTX 5060 θέλει torch από το index `cu128`.
- Νέο μοντέλο: μία συνάρτηση στο `tts.py` και μία γραμμή στο `PROVIDERS`. Αν δεν έχει δικό του
  εκτελέσιμο, ένα script στο `runners/` με τις εξαρτήσεις στην κεφαλίδα του.
- Τα scripts του `runners/` δεν ονομάζονται όπως το πακέτο που εισάγουν.
- Τα paths ορίζονται μία φορά ανά module, από το `ROOT`.

## Έλεγχος

    python -m pytest -q
    python synax/runners/chunks.py
