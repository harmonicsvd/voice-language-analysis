# Eval harness — language identification

I built a small eval pipeline to measure how the language-ID model performs
on labeled audio. Audio data is not stored in this repo; it lives in a
sibling `eval_data/` directory.

## Layout

```
eval_data/                        (outside the repo)
  scripted/{lang}/*.mp3           Common Voice read speech (~75 languages)
  sps/                            Common Voice Spontaneous Speech corpora
  eval_set/{lang}/*.mp3           consolidated labeled set — folder name = label
  results/                        raw working output

eval/
  README.md                       this file
  DATASETS.md                     where the data came from + licenses
  RESULTS.md                      what I measured and what I learned
  results/eval_results.json       per-clip predictions/confidence/latency

scripts/
  fetch_cv.py                     pull per-language clips from CV mirrors
  fetch_cv17.py                   pull clips from the CV17 parquet mirror
  build_eval_set.py               assemble eval_set/ from the raw sources
  eval_langid.py                  run the model over eval_set/ and score it
```

## Run it

```bash
# one-time: populate eval_data/ (see DATASETS.md for sources)
python scripts/fetch_cv.py              # CV scripted speech, ~75 languages
python scripts/fetch_cv17.py te sv-SE   # languages only in the CV17 mirror
# + download the spontaneous-speech corpora manually into eval_data/sps/

# assemble the labeled set
python scripts/build_eval_set.py

# run the eval
PREDICTOR=voxlingua python scripts/eval_langid.py \
    --eval-dir ../eval_data/eval_set --limit 40
```

- `--limit N` caps clips per language (5 for a smoke test, 40 for full).
- Every clip goes through the production `/analyze` pipeline
  (decode → trim → quality gate → normalize → predict), so results reflect
  real service behavior.
- Output: `eval/results/eval_results.json` with accuracy, coverage,
  calibration (ECE), per-language P/R/F1, latency, and per-clip rows.

## Notes

- Only languages the model can actually output are included in `eval_set/`
  (labels match the model's vocabulary, e.g. `iw` not `he`).
- See `RESULTS.md` for the findings and `DATASETS.md` for sources/licenses.
