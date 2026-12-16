# Datasets used for eval

This file lists every dataset I used to build the eval set, where to get it,
and its license. The audio itself is not in this repo — it lives in a sibling
`eval_data/` folder — but the scripts in `scripts/` reproduce the whole
pipeline.

## What I used

### 1. Common Voice Scripted Speech — bulk of the data

Read speech recordings across ~75 languages.

- Mirror I used: `fsicoli/common_voice_22_0` on Hugging Face
  https://huggingface.co/datasets/fsicoli/common_voice_22_0
- Second mirror for languages missing there (Telugu, Swedish):
  `fixie-ai/common_voice_17_0`
  https://huggingface.co/datasets/fixie-ai/common_voice_17_0
- Upstream: Mozilla Common Voice — https://commonvoice.mozilla.org
- License: CC0 (public domain)

For each language I sampled 40 clips into `eval_data/eval_set/{lang}/`.

### 2. Mozilla Common Voice Spontaneous Speech — unscripted speech

People answering open questions in their own words — much closer to real
call audio than read speech.

- English v6.0 corpus (the one already in this repo's parent folder):
  https://mozilladatacollective.com/datasets/cmxnwwbq500f707o0fs87uskh
- v1.0 shared-task bundle (21 low-resource languages):
  https://huggingface.co/datasets/Peacockery/mozilla-common-voice-spontaneous-speech-asr-shared-task
- License: CC0

Note: Hindi and Marathi are **not** in the spontaneous-speech release, so
for those I relied on the scripted corpora above.

### 3. The model itself

- SpeechBrain VoxLingua107: `speechbrain/lang-id-voxlingua107-ecapa`
  https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa
- License: Apache-2.0

## How I assembled the set

- `scripts/fetch_cv.py` — downloads per-language audio shards from the
  Common Voice mirrors, 40 clips per language.
- `scripts/fetch_cv17.py` — same for the parquet-based CV17 mirror.
- `scripts/build_eval_set.py` — samples everything into
  `eval_data/eval_set/{lang}/` (folder name = the label) and writes
  `labels.csv` + `manifest.json` as a human-readable index.
- `scripts/eval_langid.py` — runs the model over the set and writes
  `eval/results/eval_results.json`.

## License notes

- CC0 datasets: free to use, no attribution required.
