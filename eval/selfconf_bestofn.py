"""A2: utterance-level self-confidence predicts error + self-NLL best-of-N."""
import argparse, json, os
import numpy as np, torch
from eval.plotstyle import C_BETANLL, C_RELEASED, C_ORACLE
import matplotlib.pyplot as plt
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import mel_l2, self_nll, pearson, spearman, bootstrap_ci
from eval.calibration import load_model, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--num_samples', type=int, default=5); ap.add_argument('--tag', default='betanll')
    ap.add_argument('--max_length', type=int, default=2000)
    a = ap.parse_args(); set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    conf_all, err_all = [], []          # best (lowest self-NLL) sample's confidence vs its error
    sel_err, rand_err, oracle_err = [], [], []
    for p, g in pairs:
        gt = get_fbank_from_wav(g['audio_path'], None).numpy()             # [T,80]
        prompt_mel = get_fbank_from_wav(p['audio_path'], None).unsqueeze(0).to(a.device)
        txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
        cand = []
        for s in range(a.num_samples):
            set_seed(1000 + s)
            mel, mu, lv = m.inference(prompt_mel, txt, max_length=a.max_length, temp=1.0, return_uncertainty=True)
            gen = mel[0].cpu().numpy()
            n = min(gen.shape[0], mu.shape[0])
            conf = self_nll(mu.numpy()[:n], lv.numpy()[:n], gen[:n])
            err = mel_l2(gen, gt)
            cand.append((conf, err, gen))
        confs = np.array([c[0] for c in cand]); errs = np.array([c[1] for c in cand])
        i_sel = int(confs.argmin()); i_rand = 0; i_oracle = int(errs.argmin())
        sel_err.append(errs[i_sel]); rand_err.append(errs[i_rand]); oracle_err.append(errs[i_oracle])
        conf_all.append(confs[i_sel]); err_all.append(errs[i_sel])
    conf_all, err_all = np.array(conf_all), np.array(err_all)
    r_p, lo_p, hi_p = bootstrap_ci(conf_all, err_all, pearson)
    r_s, lo_s, hi_s = bootstrap_ci(conf_all, err_all, spearman)
    res = dict(tag=a.tag, ckpt=a.ckpt, n=len(pairs), num_samples=a.num_samples,
               pearson=r_p, pearson_ci=[lo_p, hi_p], spearman=r_s, spearman_ci=[lo_s, hi_s],
               mel_l2_selected=float(np.mean(sel_err)), mel_l2_random=float(np.mean(rand_err)),
               mel_l2_oracle=float(np.mean(oracle_err)),
               win_rate_vs_random=float(np.mean(np.array(sel_err) < np.array(rand_err))))
    os.makedirs('report/results', exist_ok=True)
    json.dump(res, open(f'report/results/a2_{a.tag}.json', 'w'), indent=2)
    print(json.dumps(res, indent=2))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(conf_all, err_all, s=16, alpha=.6, color=C_BETANLL)
    ax.set_xlabel('self-NLL (lower = more confident)'); ax.set_ylabel('mel L2 to GT')
    ax.set_title(f'{a.tag}: self-confidence vs error (Spearman {r_s:.3f})')
    fig.tight_layout(); fig.savefig(f'report/figs/selfconf_scatter_{a.tag}.png', dpi=160)
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    ax2.bar(['random', 'self-NLL', 'oracle(err)'],
            [res['mel_l2_random'], res['mel_l2_selected'], res['mel_l2_oracle']],
            color=[C_RELEASED, C_BETANLL, C_ORACLE])
    ax2.set_ylabel('mean mel L2 (lower better)'); ax2.set_title(f'{a.tag}: best-of-{a.num_samples}')
    fig2.tight_layout(); fig2.savefig(f'report/figs/bestofn_bar_{a.tag}.png', dpi=160)


if __name__ == '__main__':
    main()
