"""Self-contained generate -> SpeechT5 vocode -> HuBERT WER (works for any head via args_json)."""
import argparse, json, os
import numpy as np, torch
from transformers import LlamaTokenizerFast, Wav2Vec2Processor, HubertForCTC, SpeechT5HifiGan
from jiwer import process_words
from modules.traing_utils import get_fbank_from_wav, set_seed
from eval.calibration import load_model, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--args_json', default=None)
    ap.add_argument('--prompt_json', default='data/librispeech_testclean_prompt.local.jsonl')
    ap.add_argument('--generate_json', default='data/librispeech_testclean_generate.local.jsonl')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=100)
    ap.add_argument('--max_length', type=int, default=2000); ap.add_argument('--tag', required=True)
    ap.add_argument('--mel_scale', type=float, default=1.0, help='multiply mel before vocoding (log10->ln = 2.3026)')
    a = ap.parse_args(); set_seed(111)
    tok = LlamaTokenizerFast.from_pretrained('hf-internal-testing/llama-tokenizer', add_bos_token=True, add_eos_token=True)
    m = load_model(a.ckpt, a.device, a.args_json)
    voc = SpeechT5HifiGan.from_pretrained('microsoft/speecht5_hifigan').to(a.device).eval()
    proc = Wav2Vec2Processor.from_pretrained('facebook/hubert-large-ls960-ft')
    asr = HubertForCTC.from_pretrained('facebook/hubert-large-ls960-ft').to(a.device).eval()
    pairs = list(zip(read_jsonl(a.prompt_json), read_jsonl(a.generate_json)))[:a.limit]
    tot_err = tot_w = 0; ratios = []
    with torch.inference_mode():
        for p, g in pairs:
            pm = get_fbank_from_wav(p['audio_path'], None).unsqueeze(0).to(a.device)
            txt = torch.tensor(tok.encode(p['transcription'] + ' ' + g['transcription'])).long().reshape(1, -1).to(a.device)
            gen = m.inference(pm, txt, max_length=a.max_length)  # [1,T,80]
            ratios.append(gen.shape[1])
            wav = voc(gen[0] * a.mel_scale).clamp(-1.0, 1.0).float()  # [T*256]
            if wav.shape[0] < 4000:
                wav = torch.cat([wav, wav.new_zeros(4000 - wav.shape[0])])
            iv = proc(wav.cpu().numpy(), sampling_rate=16000, return_tensors='pt').input_values.to(a.device)
            hyp = proc.decode(torch.argmax(asr(iv).logits, -1)[0]).lower()
            meas = process_words(g['transcription'].lower(), hyp)
            tot_err += meas.substitutions + meas.deletions + meas.insertions
            tot_w += meas.substitutions + meas.deletions + meas.hits
    wer = 100.0 * tot_err / max(tot_w, 1)
    res = dict(tag=a.tag, ckpt=a.ckpt, n=len(pairs), wer=wer, n_words=int(tot_w), n_err=int(tot_err),
               mean_gen_frames=float(np.mean(ratios)))
    os.makedirs('report/results', exist_ok=True)
    json.dump(res, open(f'report/results/wer_{a.tag}.json', 'w'), indent=2)
    print(res)


if __name__ == '__main__':
    main()
