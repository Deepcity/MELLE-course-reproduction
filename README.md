# MELLE Paper Reproduction

This repository is a course reproduction project based on the original MELLE implementation.

Original repository: https://github.com/Shy-98/MELLE

## Contents

- `REPRODUCTION.md`: step-by-step reproduction notes, including environment setup, data preparation, smoke tests, quick training, inference, vocoding, and result interpretation.
- `infer_test_clean.py`: configurable test-clean inference entrypoint with CLI arguments, sharding support, optional VAD, and skip-existing behavior.
- `vocode_npy.py`: utility for converting generated MELLE mel `.npy` files into playable `.wav` files with the SpeechT5 HiFi-GAN vocoder.
- `librispeech_exp/melle/`: existing reproduced test-clean samples and metrics from the upstream non-official LibriSpeech reproduction.

## Local Artifacts

Machine-specific dataset indexes (`data/*.local*.jsonl`) and generated experiment outputs (`quick_exp/`, `smoke_exp/`, checkpoints, mel arrays, and generated wav files) are ignored by Git. Regenerate them locally by following `REPRODUCTION.md`.
