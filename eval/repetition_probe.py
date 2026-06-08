"""Repetition / looping failure probe.

Observed: the 50k-step gaussian baseline, on common phrases (e.g. "good night"), often
falls into an infinite repeat. This probe quantifies it and tests the variance-collapse
explanation: (1) utterances whose text contains common phrases loop more than controls;
(2) raising sampling temperature (injecting per-frame noise) breaks the loop; (3) in-domain
(train) vs OOD (test). Looping signal = never-stopped (hit max_length) + mel self-repeat peak.

Zero extra deps; pure inference. Run on one GPU.
"""
import argparse, json, os, re
import numpy as np, torch
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.calibration import load_model, read_jsonl
from eval.metrics_lib import mel_l2

PHRASES = ["GOOD NIGHT", "GOOD MORNING", "THANK YOU", "OF COURSE", "AT ONCE",
           "I DON'T KNOW", "MY DEAR", "HOW DO YOU DO", "GOOD BYE", "DON'T KNOW", "OLD MAN"]


def has_phrase(t):
    T = t.upper()
    return any(p in T for p in PHRASES)


def repeat_peak(mel, min_lag=25):
    """Periodicity of the generated mel: max cosine self-similarity of the (mean-removed)
    sequence at lags >= min_lag. ~1.0 => a chunk repeats verbatim (a loop)."""
    T = mel.shape[0]
    if T < 2 * min_lag + 10:
        return 0.0
    x = mel - mel.mean(0, keepdims=True)
    nx = np.linalg.norm(x, axis=1) + 1e-8
    best = 0.0
    for tau in range(min_lag, T // 2):
        a, b = x[:T - tau], x[tau:]
        v = float(((a * b).sum(1) / (nx[:T - tau] * nx[tau:])).mean())
        if v > best:
            best = v
    return best


def spk_of(p):
    m = re.search(r'/train-clean-100/(\d+)/', p)
    return m.group(1) if m else None


def build_train_pairs(jsonl, want, with_phrase):
    rows = read_jsonl(jsonl)
    byspk = {}
    for r in rows:
        byspk.setdefault(spk_of(r['audio_path']), []).append(r)
    pairs = []
    for r in rows:
        if has_phrase(r['transcription']) != with_phrase:
            continue
        others = [o for o in byspk.get(spk_of(r['audio_path']), []) if o['audio_path'] != r['audio_path']]
        if not others:
            continue
        pairs.append((others[0], r))
        if len(pairs) >= want:
            break
    return pairs


def build_test_pairs(pj, gj, want, with_phrase):
    pairs = []
    for p, g in zip(read_jsonl(pj), read_jsonl(gj)):
        if has_phrase(g['transcription']) != with_phrase:
            continue
        pairs.append((p, g))
        if len(pairs) >= want:
            break
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--args_json', default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--budget', type=int, default=800)   # generation budget (frames) ON TOP of the prompt
    ap.add_argument('--prompt_frames', type=int, default=200)  # ~3.2s reference (standardize across train/test)
    ap.add_argument('--prompt_words', type=int, default=10)    # matching ~3s of transcript
    ap.add_argument('--out', default='report/results/repetition_probe.json')
    a = ap.parse_args()
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)

    PP, GG = 'data/librispeech_testclean_prompt.local.jsonl', 'data/librispeech_testclean_generate.local.jsonl'
    groups = {
        'test_phrase':  build_test_pairs(PP, GG, a.n, True),
        'test_ctrl':    build_test_pairs(PP, GG, a.n, False),
        'train_phrase': build_train_pairs('data/librispeech_train100.local.jsonl', a.n, True),
        'train_ctrl':   build_train_pairs('data/librispeech_train100.local.jsonl', a.n, False),
    }
    plan = {'test_phrase': [0.0, 0.5, 1.0], 'test_ctrl': [0.0, 0.5, 1.0],
            'train_phrase': [0.0, 1.0], 'train_ctrl': [0.0, 1.0]}
    for k, v in groups.items():
        print(f"  group {k}: {len(v)} pairs")

    recs = []
    ex_pool = []  # (repeat_peak, gen, text) for temp=1.0 test_phrase -> pick loop vs clean examples
    for grp, pairs in groups.items():
        for temp in plan[grp]:
            for i, (p, g) in enumerate(pairs):
                try:
                    gt = get_fbank_from_wav(g['audio_path'], None).numpy()
                    # standardize the acoustic reference to ~3s (200 frames) + matching ~10-word transcript,
                    # so train (long readings) and test are comparable and not starved by a 16s prompt.
                    prompt_mel = get_fbank_from_wav(p['audio_path'], None)[:a.prompt_frames].unsqueeze(0).to(a.device)
                    plen = int(prompt_mel.shape[1])
                    ptext = ' '.join(p['transcription'].split()[:a.prompt_words])
                    txt = torch.tensor(tok.encode(ptext + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
                    set_seed(123)
                    mel, _, _ = m.inference(prompt_mel, txt, max_length=plen + a.budget, temp=temp, return_uncertainty=True)
                    gen = mel[0].cpu().numpy()
                    T = gen.shape[0]
                    rp = repeat_peak(gen)
                    recs.append(dict(group=grp, temp=temp, idx=i, length=int(T), prompt_len=plen,
                                     hit_max=bool(T >= a.budget), repeat_peak=rp,
                                     mel_l2=float(mel_l2(gen, gt)), text=g['transcription'][:90]))
                    if grp.startswith('test'):
                        ex_pool.append((rp, gen, g['transcription'][:90]))
                except Exception as e:
                    recs.append(dict(group=grp, temp=temp, idx=i, error=str(e)[:120]))
                print(f"  {grp} t{temp} #{i}: {recs[-1]}")

    os.makedirs('report/results', exist_ok=True)
    json.dump(recs, open(a.out, 'w'), indent=2)
    # save a looping example (highest repeat_peak) and a clean one (lowest) for spectrograms
    ok = [e for e in ex_pool if e[1] is not None]
    if ok:
        ok.sort(key=lambda x: x[0])
        np.save('report/results/rep_example_clean.npy', ok[0][1])
        np.save('report/results/rep_example_loop.npy', ok[-1][1])
        json.dump({'clean_text': ok[0][2], 'clean_peak': ok[0][0],
                   'loop_text': ok[-1][2], 'loop_peak': ok[-1][0]},
                  open('report/results/rep_examples_meta.json', 'w'), indent=2, ensure_ascii=False)
    print("DONE; wrote", a.out)


if __name__ == '__main__':
    main()
