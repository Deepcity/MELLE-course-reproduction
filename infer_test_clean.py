from transformers import LlamaTokenizerFast, Qwen2TokenizerFast
import numpy as np
import os
import torch
from modules.traing_utils import get_fbank_from_wav, set_seed, VADSplitter
from tqdm import tqdm
import json
from MELLE import MELLE
import argparse


def read_jsonl(jsonl_path):
    all_jsonl = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            all_jsonl.append(item)
    return all_jsonl


def get_args():
    parser = argparse.ArgumentParser(description="Generate MELLE mel samples for LibriSpeech test-clean")
    parser.add_argument("--ckpt_path", type=str, default="librispeech_exp/melle/step_400000.pt")
    parser.add_argument("--prompt_json", type=str, default="data/librispeech_testclean_prompt.jsonl")
    parser.add_argument("--generate_json", type=str, default="data/librispeech_testclean_generate.jsonl")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--prompt_save_dir", type=str, default=None)
    parser.add_argument("--generate_save_dir", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--using_vad", action="store_true")
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def main():
    args = get_args()
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not 0 <= args.shard_idx < args.num_shards:
        raise ValueError("--shard_idx must satisfy 0 <= shard_idx < num_shards")

    set_seed(args.seed)
    device = args.device
    ckpt_path = args.ckpt_path

    model = MELLE(
        using_rope=False,
        using_postnet=True,
        using_qwen2mlp=False,
        norm='layer',
        transformer_activation='relu',
        prenet_activation='relu',
        postnet_activation='tanh',
    ).to(device)

    if args.using_vad:
        vad_splitter = VADSplitter(
            aggressiveness=3,
            sample_rate=16000,
            frame_duration=30
        )
    else:
        vad_splitter = None

    text_tokenizer = LlamaTokenizerFast.from_pretrained(
        "hf-internal-testing/llama-tokenizer",
        add_bos_token=True,
        add_eos_token=True,
    )

    checkpoint = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    model.eval()

    prompt_save_dir = args.prompt_save_dir or ckpt_path.replace('.pt', 'testclean_prompt_samples')
    generate_save_dir = args.generate_save_dir or ckpt_path.replace('.pt', 'testclean_generate_samples')
    os.makedirs(prompt_save_dir, exist_ok=True)
    os.makedirs(generate_save_dir, exist_ok=True)

    prompt_datas = read_jsonl(args.prompt_json)
    generate_datas = read_jsonl(args.generate_json)
    pairs = list(zip(prompt_datas, generate_datas))
    pairs = [pair for idx, pair in enumerate(pairs) if idx % args.num_shards == args.shard_idx]

    pbar = tqdm(total=len(pairs), desc=f"Generating shard {args.shard_idx}/{args.num_shards}", ncols=100)
    with torch.inference_mode():
        for prompt_item, generate_item in pairs:
            prompt_key = os.path.splitext(os.path.basename(prompt_item['audio_path']))[0]
            generate_key = os.path.splitext(os.path.basename(generate_item['audio_path']))[0]
            prompt_path = os.path.join(prompt_save_dir, f'{prompt_key}.npy')
            generate_path = os.path.join(generate_save_dir, f'{generate_key}.npy')
            if args.skip_existing and os.path.exists(prompt_path) and os.path.exists(generate_path):
                pbar.update(1)
                continue

            prompt_mel = get_fbank_from_wav(prompt_item['audio_path'], vad_splitter).unsqueeze(0).to(device)

            if isinstance(text_tokenizer, LlamaTokenizerFast):
                txt = torch.tensor(
                    text_tokenizer.encode(prompt_item['transcription'] + " " + generate_item['transcription'])
                ).long().reshape(1, -1).to(device)
            elif isinstance(text_tokenizer, Qwen2TokenizerFast):
                txt = torch.tensor(
                    text_tokenizer(prompt_item['transcription'] + " " + generate_item['transcription'])["input_ids"]
                ).long().reshape(1, -1).to(device) + 1
            else:
                raise TypeError(f"Unsupported tokenizer type: {type(text_tokenizer)}")

            outputs = model.inference(prompt_mel, txt, max_length=args.max_length)

            np.save(prompt_path, prompt_mel[0].cpu().numpy())
            np.save(generate_path, outputs[0].cpu().numpy())
            pbar.update(1)


if __name__ == "__main__":
    main()
