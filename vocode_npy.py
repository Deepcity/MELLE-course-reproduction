import argparse
from pathlib import Path

import numpy as np
import torch
import torchaudio
from tqdm import tqdm
from transformers import SpeechT5HifiGan


def get_args():
    parser = argparse.ArgumentParser(description="Convert MELLE mel .npy files to playable .wav files.")
    parser.add_argument("--input", type=str, default=None, help="A single .npy file to vocode.")
    parser.add_argument("--input_dir", type=str, default=None, help="Directory containing .npy files.")
    parser.add_argument("--glob", type=str, default="*.npy", help="Glob used with --input_dir.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory. Defaults to input file dirs.")
    parser.add_argument("--suffix", type=str, default="_gen.wav", help="Suffix appended to the input file name.")
    parser.add_argument("--vocoder", type=str, default="microsoft/speecht5_hifigan")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def collect_inputs(args):
    if bool(args.input) == bool(args.input_dir):
        raise ValueError("Specify exactly one of --input or --input_dir.")

    if args.input:
        paths = [Path(args.input)]
    else:
        paths = sorted(Path(args.input_dir).glob(args.glob))

    paths = [path for path in paths if path.suffix == ".npy"]
    if args.max_files is not None:
        paths = paths[: args.max_files]
    if not paths:
        raise FileNotFoundError("No .npy files found.")
    return paths


def output_path_for(input_path, output_dir, suffix):
    out_dir = Path(output_dir) if output_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{input_path.name}{suffix}"


def load_mel(path):
    mel = np.load(path)
    if mel.ndim != 2:
        raise ValueError(f"{path} must be a 2D mel array, got shape {mel.shape}")
    if mel.shape[-1] != 80 and mel.shape[0] == 80:
        mel = mel.T
    if mel.shape[-1] != 80:
        raise ValueError(f"{path} must have 80 mel bins, got shape {mel.shape}")
    return torch.from_numpy(mel).float()


def main():
    args = get_args()
    paths = collect_inputs(args)

    vocoder = SpeechT5HifiGan.from_pretrained(args.vocoder).to(args.device)
    vocoder.eval()
    sample_rate = getattr(vocoder.config, "sampling_rate", 16000)

    with torch.inference_mode():
        for path in tqdm(paths, desc="Vocoding", ncols=100):
            out_path = output_path_for(path, args.output_dir, args.suffix)
            if args.skip_existing and out_path.exists():
                continue

            mel = load_mel(path).to(args.device)
            waveform = vocoder(mel).detach().float().cpu()
            waveform = waveform.clamp(-1.0, 1.0)
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)

            torchaudio.save(str(out_path), waveform, sample_rate)


if __name__ == "__main__":
    main()
