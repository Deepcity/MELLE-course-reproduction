"""A3: calibration audit of MELLE's predicted per-frame variance (teacher-forced)."""
import argparse, json, os
import numpy as np, torch
from MELLE import MELLE
from modules.traing_utils import get_fbank_from_wav, set_seed
from transformers import LlamaTokenizerFast
from eval.metrics_lib import ence, reliability_bins, pearson, spearman


def load_model(ckpt, device, args_json=None):
    cfg = dict(using_rope=False, using_postnet=True, using_qwen2mlp=False,
               norm='layer', transformer_activation='relu', prenet_activation='relu',
               postnet_activation='tanh', head_type='gaussian')
    if args_json and os.path.exists(args_json):
        a = json.load(open(args_json))
        for k in ('using_rope', 'using_postnet', 'using_qwen2mlp', 'norm', 'transformer_activation',
                  'prenet_activation', 'postnet_activation', 'head_type'):
            if k in a:
                cfg[k] = a[k]
    m = MELLE(**cfg).to(device)
    m.load_state_dict(torch.load(ckpt, map_location='cpu')['model'])
    m.eval()
    return m


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer',
                                             add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    prompts, gens = read_jsonl(a.prompt_json), read_jsonl(a.generate_json)
    pairs = list(zip(prompts, gens))
    if a.limit:
        pairs = pairs[:a.limit]
    all_lv, all_se = [], []
    utt_lv, utt_err = [], []
    for p, g in pairs:
        mel = get_fbank_from_wav(g['audio_path'], None).unsqueeze(0).to(a.device)  # [1,T,80]
        ml = torch.tensor([mel.shape[1]], device=a.device)
        txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
        tl = torch.tensor([txt.shape[1]], device=a.device)
        mu, lv, y = m.calibration_forward(mel=mel, mel_lengths=ml, txt=txt, txt_lengths=tl)
        se = (y - mu) ** 2
        all_lv.append(lv.ravel()); all_se.append(se.ravel())
        utt_lv.append(float(lv.mean())); utt_err.append(float(se.mean()))
    lv = np.concatenate(all_lv); se = np.concatenate(all_se); pv = np.exp(lv)
    rmv, rmse, counts = reliability_bins(pv, se, n_bins=15)
    res = dict(
        ckpt=a.ckpt, n_utts=len(pairs), n_frames=int(len(lv)),
        ence=ence(pv, se, 15),
        frame_pearson_logvar_vs_logsqerr=pearson(lv, np.log(se + 1e-8)),
        pred_var_mean=float(pv.mean()), sq_err_mean=float(se.mean()),
        logvar_std=float(lv.std()),
        utt_pearson=pearson(utt_lv, utt_err), utt_spearman=spearman(utt_lv, utt_err),
        reliability=dict(rmv=rmv.tolist(), rmse=rmse.tolist(), counts=counts.tolist()),
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != 'reliability'}, indent=2))


if __name__ == '__main__':
    main()
