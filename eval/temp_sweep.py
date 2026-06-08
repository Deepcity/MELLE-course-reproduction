"""A1: global sampling-temperature characterization (GV-ratio / diversity)."""
import argparse, json, os
import numpy as np, torch
from eval.plotstyle import C_BETANLL
import matplotlib.pyplot as plt
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import gv_ratio, frame_variability, sample_diversity
from eval.calibration import load_model, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=60)
    ap.add_argument('--temps', default='0.0,0.3,0.5,0.7,1.0,1.3'); ap.add_argument('--tag', default='betanll')
    ap.add_argument('--div_samples', type=int, default=2)
    ap.add_argument('--max_length', type=int, default=2000)
    a = ap.parse_args(); set_seed(111)
    temps = [float(t) for t in a.temps.split(',')]
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    out = {}
    for tmp in temps:
        gvs, fvs, divs = [], [], []
        for p, g in pairs:
            gt = get_fbank_from_wav(g['audio_path'], None).numpy()
            pm = get_fbank_from_wav(p['audio_path'], None).unsqueeze(0).to(a.device)
            txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
            samples = []
            for s in range(a.div_samples):
                set_seed(2000 + s)
                gen = m.inference(pm, txt, max_length=a.max_length, temp=tmp)[0].cpu().numpy()
                samples.append(gen)
            gvs.append(gv_ratio(samples[0], gt)); fvs.append(frame_variability(samples[0]))
            divs.append(sample_diversity(samples))
        out[str(tmp)] = dict(gv_ratio=float(np.mean(gvs)), frame_var=float(np.mean(fvs)),
                             diversity=float(np.mean(divs)))
        print(tmp, out[str(tmp)])
    os.makedirs('report/results', exist_ok=True)
    json.dump(dict(tag=a.tag, ckpt=a.ckpt, n=len(pairs), temps=out),
              open(f'report/results/a1_{a.tag}.json', 'w'), indent=2)
    xs = temps
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, key in enumerate(['gv_ratio', 'frame_var', 'diversity']):
        ax[i].plot(xs, [out[str(t)][key] for t in temps], 'o-', color=C_BETANLL); ax[i].set_xlabel('temperature')
        ax[i].set_title(key)
    fig.suptitle(f'{a.tag}: global temperature characterization'); fig.tight_layout()
    fig.savefig(f'report/figs/temp_sweep_{a.tag}.png', dpi=160)


if __name__ == '__main__':
    main()
