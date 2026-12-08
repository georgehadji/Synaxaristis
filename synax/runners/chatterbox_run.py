# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["chatterbox-tts", "soundfile"]
#
# [tool.uv]
# # chatterbox-tts pins torch 2.6.0, which has no kernels for the RTX 50 series
# override-dependencies = ["torch>=2.7", "torchaudio>=2.7"]
#
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cu128"
# ///
"""Read Greek text with Chatterbox Multilingual (MIT), cloning the voice in --ref.

Run through uv, which builds the environment from the header above:
    uv run synax/runners/chatterbox_run.py --text "..." --ref voice.wav --out out.wav

Not named chatterbox.py: the script's folder is on sys.path, so that name
would shadow the package.
"""
import argparse

import numpy
import soundfile
import torch
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

from chunks import chunks

LIMIT = 250  # characters per call; the model drifts on longer input


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = ChatterboxMultilingualTTS.from_pretrained(
        device="cuda" if torch.cuda.is_available() else "cpu")
    pause = numpy.zeros(int(model.sr * 0.3), dtype=numpy.float32)
    audio = []
    for chunk in chunks(args.text, LIMIT):
        wav = model.generate(chunk, language_id="el", audio_prompt_path=args.ref)
        audio += [wav.squeeze().cpu().numpy(), pause]
    soundfile.write(args.out, numpy.concatenate(audio), model.sr, subtype="PCM_16")


if __name__ == "__main__":
    main()
