# Web app: design and scaling

The web app turns the reproduced PRLVS model into a product: upload a video of 6–60 s, get back a summary of at
most 15% of its length (9 s for a 60 s video). Code: `webapp/`.

## Architecture

```
Browser (Next.js + React + Tailwind, Vercel)
   │  POST /api/jobs (upload)          GET /api/jobs/{id} (poll every 2 s)     GET /api/jobs/{id}/video
   ▼
FastAPI on Render (Docker, FFmpeg) ── one worker thread, in-memory job table, temp files deleted after 1 h
   │
   ├─ 1 Sample    FFmpeg, every round(fps/2)-th frame → ~121 frames for 60 s
   ├─ 2 Features  BVLC GoogLeNet pool5, ONNX Runtime, batches of 8 → (n, 1024), L2-normalised
   ├─ 3 Scenes    kernel temporal segmentation, ~1 shot per 10 frames
   ├─ 4 PRLVS     two LSTM actor policies in NumPy, greedy, ≤ 50 steps, 10 key frames
   ├─ 5 Select    clips of 1.5–4 s centred on groups of key frames, up to 15% of the duration
   └─ 6 Render    FFmpeg trim + concat → H.264/AAC MP4 (faststart)
```

## Choices and reasons

| Part | Choice | Reason |
|---|---|---|
| Front end | Next.js (App Router) + React + Tailwind, static page on Vercel | Fast CDN delivery; nothing needs server code; React state machine for upload → progress → result |
| API | FastAPI in Docker on Render | Python matches the model code; Docker pins FFmpeg |
| Job pattern | Upload returns a job id; the page polls | A free Render instance (0.1 CPU) needs 1–2 min per video, too long for one request; polling gives a progress bar and survives proxies |
| Features | BVLC GoogLeNet pool5 via ONNX Runtime | Same CNN family as the benchmark features PRLVS was trained on: measured cosine 0.957 / 0.954 against the stored TVSum features (control: ~0.40); no PyTorch on the server |
| Sampling | Every round(fps/2)-th frame | Matches how the benchmark sampled; FFmpeg's `fps=2` filter dropped the match to 0.85 |
| Shots | KTS with n/10 segments | The SumMe/TVSum files have almost exactly one change point per 10 sampled frames |
| Model | PRLVS baseline, paper settings, trained on all 25 SumMe videos; NumPy runtime | Cross-validation numbers are already reported; NumPy keeps the image small and is tested to match PyTorch decision for decision |
| Length and clips | Clips of 1.5–4 s centred on groups of key frames, inside their scene; groups with more key frames first; total 15% | The benchmark's whole-shot knapsack fits only 1–2 of the ~5 s shots into 9 s, so a short video's summary was one long clip from one place. Centred clips spread the summary over the video and use the whole budget. The research evaluation keeps the benchmark rule. |

## Measured (60 s clip, one CPU core)

| Stage | Time |
|---|---:|
| Decode and sample 121 frames | ~0.9 s |
| GoogLeNet features | ~6–8.6 s (47 ms/frame batched, 71 ms unbatched) |
| KTS | 0.02 s |
| PRLVS + knapsack | 0.4 s |
| Cut and encode | 0.9 s |
| Peak memory | ~200 MB |

Live (Render free plan, 0.1 CPU): the same clip gives a 9.0 s summary made of 6 clips of 1.5 s from 12 scenes
(2 of 10 key frames moved in 8 policy steps) in about 90 s of processing, about 50 s of it GoogLeNet. With the first
version (whole shots + knapsack) the same clip gave 7.0 s from 2 shots, and a 47 s upload gave a single 5 s clip
from the start of the video; that is why selection changed.

Live URLs: page https://prlvs-summariser.vercel.app, API https://prlvs-summariser-api.onrender.com. The Vercel
project was deployed by uploading `webapp/web` through the Vercel API, because the Vercel account is not linked to
GitHub; linking it in Vercel's project settings turns on deploy-on-push. The Render service auto-deploys on pushes
that touch `webapp/api`.

## Training: offline only

The model is trained once, offline (`scripts/train_deploy_model.py`, all 25 SumMe videos, paper settings), and the
weights are frozen into the image. The server never trains. Reasons: the PRLVS reward is unsupervised and users give
no labels, so retraining on uploads only refits the same reward; there is no way to check an update automatically
(the model already scores about the same as random key frames); the free server has 0.1 CPU; learning from public
uploads invites poisoning; frozen weights keep every result traceable to one model version.

When feedback exists (thumbs up/down, watch-through), retrain as an offline batch weekly or once ~1,000 new rated
videos arrive, warm-started from the current weights; release only if SumMe/TVSum cross-validation does not drop and
the model beats the random-key-frame control; shadow, then 10% traffic; keep versioned weights for one-step rollback.

## Scaling path

1. **Today:** one instance; API and worker in one process; jobs in memory; local temp files. Limits: one video at a
   time, jobs lost on restart.
2. **Stateless API:** browser uploads to object storage (S3/R2) with a presigned URL; job rows in Postgres or
   Redis; summaries served from storage behind a CDN.
3. **Queue + workers:** Redis/RQ, Celery or SQS between API and workers; workers autoscale on queue length;
   retries, time limits, idempotent job ids.
4. **Faster inference:** larger CNN batches, int8 GoogLeNet (1.27× per the ONNX model zoo; features must be
   re-validated), GPU workers with ONNX Runtime CUDA. The CNN is ~80% of the time.
5. **Avoid repeat work:** inference is deterministic, so cache results by a hash of the uploaded file.
6. **Operate it:** per-stage timings, queue length, p95 latency, error rate, per-IP rate limits.

Capacity: ~11 CPU-seconds per 60 s video → ~300 videos per core-hour; 10,000 videos/day ≈ 31 CPU-hours/day ≈ 1.3
busy cores on average, so 4 worker cores absorb a 3× peak.

## Caveat

PRLVS scored 36.0% F in 5-fold cross-validation against 35.7% for its random starting key frames. The app shows
the pipeline end to end and reports, for every video, how many key frames the policy moved.
