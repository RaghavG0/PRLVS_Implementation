# PRLVS video summariser (web app)

Upload a video of 6–60 s and get a summary of at most 15% of its length, chosen by the PRLVS model from this
repository. The plan, design reasons and scaling notes are in [docs/web_app.md](../docs/web_app.md).

```
webapp/
  api/   FastAPI service (Docker, Render): upload → job → summary MP4
  web/   Next.js + React + Tailwind front end (Vercel)
```

## Pipeline

1. **Sample**: FFmpeg keeps every round(fps/2)-th frame (about 2 per second), resized to 224×224, as the
   benchmark files do.
2. **Features**: BVLC GoogLeNet pool5 (ONNX model zoo, run with ONNX Runtime), L2-normalised.
3. **Scenes**: kernel temporal segmentation with about one shot per 10 sampled frames (`app/kts.py`).
4. **PRLVS**: the baseline model at the paper's settings, trained on all 25 SumMe videos
   (`scripts/train_deploy_model.py`), run in NumPy (`app/prlvs.py`). Greedy actions from seed 0, so the same
   video always gives the same summary.
5. **Select** (`select_clips` in `app/pipeline.py`): nearby key frames in the same scene are grouped; each group
   becomes a clip of 1.5–4 s centred on it and kept inside its scene; groups with more key frames go first until
   the budget (15% of the video's length) is used. A 60 s video gives about 9 s from 4–6 parts of the video.
   This differs from the benchmark protocol (whole shots + knapsack, still used in `src/evaluation`): whole
   ~5 s shots let only one or two shots fit a 9 s budget, which made summaries of short videos one long clip.
6. **Render**: FFmpeg trims the clips and concatenates them in time order into H.264/AAC MP4.

Measured checks:

- Features from this pipeline match the benchmark's stored GoogLeNet features at cosine 0.957 and 0.954 on
  two TVSum videos, against about 0.40 for mismatched frames.
- The NumPy policy makes the same decisions as the PyTorch code (`tests/test_prlvs_equivalence.py`).
- A 60 s clip took about 8 s end to end on one CPU core, with peak memory of about 200 MB.

## Run locally

```bash
# API
cd webapp/api
pip install -r requirements-dev.txt
python scripts/fetch_googlenet.py model/googlenet_pool5.onnx   # 23 MB, checksum-verified
uvicorn app.main:app --port 8000
pytest -q                                                      # 10 tests

# front end
cd webapp/web
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

The PRLVS weights (`webapp/api/model/prlvs_baseline_all.npz`, 10.5 MB) are committed. To rebuild them:

```bash
python scripts/train_deploy_model.py --seed 0 --out checkpoints/deploy/prlvs_baseline_all.pt   # ~15 min CPU
python webapp/api/scripts/export_weights.py checkpoints/deploy/prlvs_baseline_all.pt webapp/api/model/prlvs_baseline_all.npz
```

## Configuration (API environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated origins allowed by CORS (set to the front-end URL) |
| `MAX_SECONDS` | `60` | Longest accepted video |
| `MAX_MB` | `50` | Largest accepted upload |
| `SUMMARY_BUDGET` | `0.15` | Summary length as a share of the video |
| `MAX_QUEUE` | `5` | Jobs waiting or running before new uploads get HTTP 503 |
| `ORT_THREADS` | `1` | ONNX Runtime threads |

Front end: `NEXT_PUBLIC_API_URL` = the API's base URL.

## Model caveat

In 5-fold cross-validation this model scored 36.0% F on SumMe, against 35.7% for the random key frames it
starts from (`docs/experiments.md`). The site shows the pipeline running end to end, and it reports how many
key frames the policy moved for each video.
