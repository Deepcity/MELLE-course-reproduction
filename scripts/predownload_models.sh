#!/usr/bin/env bash
set -e
export HF_HOME=/home/sungang/xmu-course/MELLE-report/hf_cache
export HF_HUB_DISABLE_XET=1
export http_proxy=http://127.0.0.1:17899 https_proxy=http://127.0.0.1:17899
.venv/bin/python - <<'PY'
ok = {}
try:
    from transformers import Wav2Vec2Processor, HubertForCTC
    Wav2Vec2Processor.from_pretrained("facebook/hubert-large-ls960-ft")
    HubertForCTC.from_pretrained("facebook/hubert-large-ls960-ft")
    ok["hubert"] = True
except Exception as e:
    ok["hubert"] = f"FAIL: {e}"
try:
    from transformers import SpeechT5HifiGan
    SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
    ok["vocoder"] = True
except Exception as e:
    ok["vocoder"] = f"FAIL: {e}"
import json; print(json.dumps(ok, indent=2))
PY
