"""TTS providers. Each is synthesize(text, voice, out_path) and writes one .wav.

Every model runs in its own environment as a subprocess (uvx), because the
models need different versions of torch.
"""
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POCKET_REPO = "myned-ai/pocket-tts-greek"
TORCH_CUDA = "https://download.pytorch.org/whl/cu128"  # RTX 50 series needs torch >= 2.7


def _run(command):
    # errors="replace": the tools' log output is not always UTF-8 on Windows
    subprocess.run(command, check=True, capture_output=True, text=True,
                   encoding="utf-8", errors="replace")


def _cached(repo, file, folder):
    """Local copy of a Hugging Face file, downloaded once into cache/<folder>/."""
    path = ROOT / "cache" / folder / Path(file).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")  # a broken download must not look complete
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{file}", partial)
        partial.replace(path)
    return path


def reference(voice):
    """A voice clip in cache/voices/ for the cloning models to imitate: your own
    recording, or else a Pocket TTS Greek voice (Mozilla Common Voice, CC0)."""
    return _cached(POCKET_REPO, f"voices/{voice}.wav", "voices")


def _pocket(config):
    def synthesize(text, voice, out_path):
        _run(["uvx", "pocket-tts", "generate",
              "--config", f"hf://{POCKET_REPO}/{config}",
              "--voice", f"hf://{POCKET_REPO}/voices/{voice}.wav",
              "--text", text, "--output-path", str(out_path)])
    return synthesize


def omnivoice(text, voice, out_path):
    """OmniVoice (weights CC BY-NC), on GPU. Without --ref_text it transcribes
    the reference clip itself with Whisper."""
    # triton-windows: transformers' GPU kernels import triton, which has no official Windows build
    _run(["uvx", "--index", TORCH_CUDA, "--with", "triton-windows",
          "--from", "omnivoice", "omnivoice-infer",
          "--model", "k2-fsa/OmniVoice", "--language", "el",
          "--text", text, "--ref_audio", str(reference(voice)), "--output", str(out_path)])


def chatterbox(text, voice, out_path):
    """Chatterbox Multilingual (MIT), on GPU. Its environment is in the runner's header."""
    _run(["uv", "run", str(ROOT / "synax" / "runners" / "chatterbox_run.py"),
          "--text", text, "--ref", str(reference(voice)), "--out", str(out_path)])


def f5greek(text, voice, out_path):
    """F5-TTS-Greek (CC BY-NC), on GPU. An empty --ref_text makes it transcribe the
    reference clip itself."""
    repo = "PetrosStav/F5-TTS-Greek"
    # Python 3.11: f5-tts pins a pydantic that has no wheels for newer Pythons
    # torchaudio < 2.9: later versions load audio through torchcodec, which needs FFmpeg installed
    _run(["uvx", "--python", "3.11", "--index", TORCH_CUDA,
          "--with", "torch<2.9", "--with", "torchaudio<2.9",
          "--from", "f5-tts", "f5-tts_infer-cli",
          "--model", "F5TTS_Base",
          "--ckpt_file", str(_cached(repo, "model_325000.safetensors", "f5-greek")),
          "--vocab_file", str(_cached(repo, "vocab.txt", "f5-greek")),
          "--ref_audio", str(reference(voice)), "--ref_text", "",
          "--gen_text", text.lower(),  # the model skips capital letters (see its card)
          "--output_dir", str(out_path.parent), "--output_file", out_path.name])


def greektts(text, voice, out_path):
    """GreekTTS-1.5 (Apache-2.0), on GPU. It has one voice of its own; `voice` is unused."""
    _run(["uv", "run", str(ROOT / "synax" / "runners" / "greektts_run.py"),
          "--text", text, "--out", str(out_path)])


def edge(text, voice, out_path):
    """Microsoft's online voices through edge-tts. A reference for what good Greek
    TTS sounds like, not a candidate: it is an unofficial use of a cloud service."""
    mp3 = out_path.with_suffix(".mp3")
    _run(["uvx", "edge-tts", "--voice", voice, "--text", text, "--write-media", str(mp3)])
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), str(out_path)])
    mp3.unlink()


# name -> (synthesize function, default voice)
PROVIDERS = {
    "pocket": (_pocket("greek.yaml"), "kostas"),         # 6 layers, CC BY 4.0, CPU
    "pocket24": (_pocket("greek_24l.yaml"), "kostas"),   # its 24-layer teacher: slower, fuller
    "omnivoice": (omnivoice, "kostas"),
    "chatterbox": (chatterbox, "kostas"),
    "f5greek": (f5greek, "kostas"),
    "greektts": (greektts, "moira"),
    "edge": (edge, "el-GR-NestorasNeural"),
}
