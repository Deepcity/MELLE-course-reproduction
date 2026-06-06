"""Dump raw teacher-forced (logvar, squared-error) for richer figures (histograms, density)."""
import argparse, json, os
import numpy as np, torch
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.calibration import load_model, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=150)
    ap.add_argument('--max_frames', type=int, default=300000); ap.add_argument('--out', required=True)
    a = ap.parse_args(); set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer', add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    LV, SE, utt_lv, utt_err = [], [], [], []
    for p, g in pairs:
        mel = get_fbank_from_wav(g['audio_path'], None).unsqueeze(0).to(a.device)
        ml = torch.tensor([mel.shape[1]], device=a.device)
        txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
        tl = torch.tensor([txt.shape[1]], device=a.device)
        mu, lv, y = m.calibration_forward(mel=mel, mel_lengths=ml, txt=txt, txt_lengths=tl)
        se = (y - mu) ** 2
        LV.append(lv.ravel()); SE.append(se.ravel())
        utt_lv.append(float(lv.mean())); utt_err.append(float(se.mean()))
    LV = np.concatenate(LV); SE = np.concatenate(SE)
    if len(LV) > a.max_frames:  # subsample frames for plotting
        idx = np.random.default_rng(0).choice(len(LV), a.max_frames, replace=False)
        LV, SE = LV[idx], SE[idx]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, logvar=LV.astype(np.float32), sq_err=SE.astype(np.float32),
                        utt_logvar=np.array(utt_lv), utt_err=np.array(utt_err))
    print(f"{a.out}: frames={len(LV)} utts={len(pairs)} mean_predvar={float(np.exp(LV).mean()):.4f} mean_sqerr={float(SE.mean()):.4f}")


if __name__ == '__main__':
    main()
