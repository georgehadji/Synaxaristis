# /// script
# requires-python = ">=3.11,<3.13"
# # triton-windows: transformers' GPU kernels import triton, which has no official Windows build
# dependencies = ["omnivoice", "soundfile", "triton-windows; sys_platform == 'win32'"]
#
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cu128"
# ///
"""Read Greek text files with OmniVoice (weights CC BY-NC), cloning the voice in --ref.
The model loads once for all the files.

Run through uv, which builds the environment from the header above:
    uv run synax/runners/omnivoice_run.py --ref voice.wav a.txt b.txt

Each text file holds one paragraph per line; its audio is written next to it as .wav.
"""
import argparse
import time
from pathlib import Path

import numpy
import soundfile
import torch
from omnivoice.models.omnivoice import OmniVoice
from omnivoice.utils.common import get_best_device

PAUSE = 0.7  # seconds of silence between paragraphs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("texts", nargs="+", type=Path)
    args = parser.parse_args()

    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice", device_map=get_best_device(), dtype=torch.float16)
    voice = model.create_voice_clone_prompt(ref_audio=args.ref)  # transcribes the clip once
    pause = numpy.zeros(int(model.sampling_rate * PAUSE), dtype=numpy.float32)
    for path in args.texts:
        started = time.time()
        audio = []
        for paragraph in path.read_text("utf-8").splitlines():
            if paragraph.strip():
                wav = model.generate(text=paragraph, language="el", voice_clone_prompt=voice)[0]
                audio += [numpy.asarray(wav, dtype=numpy.float32).reshape(-1), pause]
        audio = numpy.concatenate(audio)
        part = path.with_suffix(".part.wav")  # a run that is interrupted leaves no half-written .wav
        soundfile.write(part, audio, model.sampling_rate, subtype="PCM_16")
        part.replace(path.with_suffix(".wav"))
        print(f"  {path.stem}: {len(audio) / model.sampling_rate:.0f}s audio "
              f"in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
