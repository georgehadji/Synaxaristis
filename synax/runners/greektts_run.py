# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["torch", "transformers", "peft", "accelerate", "snac", "soundfile"]
#
# [[tool.uv.index]]
# url = "https://download.pytorch.org/whl/cu128"
# ///
"""Read Greek text with GreekTTS-1.5 (Apache-2.0): Orpheus 3B plus Moira.AI's
LoRA adapters. One fixed voice, no cloning. Follows the model card's code.

    uv run synax/runners/greektts_run.py --text "..." --out out.wav
"""
import argparse

import numpy
import soundfile
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

from chunks import chunks

BASE = "unsloth/orpheus-3b-0.1-ft"
ADAPTERS = "moiralabs/GreekTTS-1.5"
RATE = 24000
LIMIT = 140  # characters per call: about 12 s of speech, inside the 2048-token training window
START_OF_HUMAN, END_OF_TEXT, END_OF_HUMAN = 128259, 128009, 128260
START_OF_SPEECH, END_OF_SPEECH, FIRST_AUDIO_TOKEN = 128257, 128258, 128266


def decode(tokens, snac):
    """Orpheus audio tokens (7 per frame, each offset by its slot) to a waveform."""
    codes = [t - FIRST_AUDIO_TOKEN for t in tokens[:len(tokens) // 7 * 7]]
    layers = [[], [], []]
    for i in range(0, len(codes), 7):
        for slot, layer in enumerate((0, 1, 2, 2, 1, 2, 2)):
            layers[layer].append(codes[i + slot] - slot * 4096)
    if not layers[0] or min(map(min, layers)) < 0 or max(map(max, layers)) >= 4096:
        return numpy.zeros(0, dtype=numpy.float32)  # the model produced no usable audio
    with torch.inference_mode():
        audio = snac.decode([torch.tensor(layer).unsqueeze(0) for layer in layers])
    return audio.squeeze().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    # half precision: 3.3 billion weights fit the 8 GB card without 4-bit quantization
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16).to("cuda")
    # downloaded by hand: peft does not find adapter weights in a repo subfolder
    adapters = snapshot_download(ADAPTERS, allow_patterns=["checkpoint-264000/adapter_*"])
    model = PeftModel.from_pretrained(model, f"{adapters}/checkpoint-264000")
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")  # stays on CPU, it is small

    pause = numpy.zeros(int(RATE * 0.3), dtype=numpy.float32)
    audio = []
    for chunk in chunks(args.text, LIMIT):
        text_ids = tokenizer(chunk, return_tensors="pt").input_ids
        prompt = torch.cat([torch.tensor([[START_OF_HUMAN]]), text_ids,
                            torch.tensor([[END_OF_TEXT, END_OF_HUMAN]])], dim=1).to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                input_ids=prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=1800,
                do_sample=True, temperature=0.6, top_p=0.95, repetition_penalty=1.1,
                eos_token_id=END_OF_SPEECH)[0].tolist()
        if START_OF_SPEECH in generated:  # keep what follows the last start-of-speech
            generated = generated[len(generated) - generated[::-1].index(START_OF_SPEECH):]
        audio += [decode([t for t in generated if t != END_OF_SPEECH], snac), pause]
    soundfile.write(args.out, numpy.concatenate(audio), RATE, subtype="PCM_16")


if __name__ == "__main__":
    main()
