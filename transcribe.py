"""Greedy batch transcription for every WAV under <split>/audio."""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from transformers import pipeline, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", help="Split directory, audio directory, or Kaggle audio path, e.g. /kaggle/input/datasets/nnn2775/audio1/audio")
    ap.add_argument("model", help="HF model id, e.g. vinai/PhoWhisper-medium")
    ap.add_argument("output", help="Output JSON path")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    set_seed(42)
    # Accept a split directory, an audio directory, or an explicit Kaggle-mounted path.
    root = Path(args.split)
    audio_root = root / "audio" if (root / "audio").is_dir() else root
    if not audio_root.is_dir():
        raise SystemExit(f"Audio directory not found: {audio_root}")
    files = sorted(audio_root.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No WAV files found under {audio_root}")
    asr = pipeline("automatic-speech-recognition", model=args.model,
                   torch_dtype=torch.float16 if "cuda" in args.device else torch.float32,
                   device=args.device)
    result = {}
    gen = {"language": "vi", "task": "transcribe", "num_beams": 1, "do_sample": False}
    for start in range(0, len(files), args.batch_size):
        batch = files[start:start + args.batch_size]
        clips = []
        for path in batch:
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            clips.append({"raw": audio, "sampling_rate": sr})
        outputs = asr(clips, batch_size=args.batch_size, generate_kwargs=gen)
        for path, output in zip(batch, outputs):
            result[path.relative_to(audio_root.parent if audio_root.name == "audio" else audio_root).as_posix()] = output["text"].strip()
        print(f"{min(start + len(batch), len(files))}/{len(files)}", flush=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(result)} transcripts to {args.output}")


if __name__ == "__main__":
    main()
