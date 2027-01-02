"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getJob, health, LIMITS, uploadVideo, videoUrl, type JobStatus, type SummaryResult } from "@/lib/api";

type Phase =
  | { kind: "idle" }
  | { kind: "ready"; file: File; url: string; seconds: number | null }
  | { kind: "uploading"; file: File; url: string; fraction: number }
  | { kind: "processing"; file: File; url: string; job: JobStatus | null; id: string }
  | { kind: "done"; file: File; url: string; id: string; result: SummaryResult };

const STAGES = ["sampling frames", "extracting features", "finding shots", "running PRLVS", "rendering summary"];

const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const mb = (bytes: number) => (bytes / 1048576).toFixed(1);

function videoDuration(url: string): Promise<number | null> {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.preload = "metadata";
    v.onloadedmetadata = () => resolve(Number.isFinite(v.duration) ? v.duration : null);
    v.onerror = () => resolve(null);
    v.src = url;
  });
}

export default function Summarizer() {
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [error, setError] = useState<string | null>(null);
  const [server, setServer] = useState<"checking" | "ready" | "waking">("checking");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const pollRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Wake the free server as soon as the page opens, so it is ready by the time a video is chosen.
  useEffect(() => {
    let alive = true;
    const slow = setTimeout(() => alive && setServer("waking"), 2500);
    const ping = async (tries: number): Promise<void> => {
      try {
        if (await health()) {
          if (alive) setServer("ready");
          return;
        }
      } catch {}
      if (alive && tries > 0) {
        await new Promise((r) => setTimeout(r, 5000));
        return ping(tries - 1);
      }
    };
    ping(24).finally(() => clearTimeout(slow));
    return () => {
      alive = false;
      clearTimeout(slow);
    };
  }, []);

  useEffect(() => () => { if (pollRef.current) clearTimeout(pollRef.current); }, []);

  const choose = useCallback(async (file: File | undefined) => {
    setError(null);
    if (!file) return;
    if (!file.type.startsWith("video/") && !/\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.name)) {
      setError("That file isn't a video. Use MP4, MOV or WebM.");
      return;
    }
    if (file.size > LIMITS.maxMB * 1048576) {
      setError(`The file is ${mb(file.size)} MB; the limit is ${LIMITS.maxMB} MB.`);
      return;
    }
    const url = URL.createObjectURL(file);
    const seconds = await videoDuration(url);
    if (seconds !== null && seconds > LIMITS.maxSeconds + 1) {
      setError(`The video is ${Math.round(seconds)} s long; the limit is ${LIMITS.maxSeconds} s.`);
      return;
    }
    if (seconds !== null && seconds < LIMITS.minSeconds) {
      setError(`The video is ${seconds.toFixed(1)} s long; it needs at least ${LIMITS.minSeconds} s.`);
      return;
    }
    setPhase({ kind: "ready", file, url, seconds });
  }, []);

  const poll = useCallback((id: string, file: File, url: string) => {
    const tick = async () => {
      try {
        const job = await getJob(id);
        if (job.status === "error") {
          setError(`Processing failed: ${job.error}`);
          setPhase({ kind: "ready", file, url, seconds: null });
          return;
        }
        if (job.status === "done" && job.result) {
          setPhase({ kind: "done", file, url, id, result: job.result });
          return;
        }
        setPhase({ kind: "processing", file, url, id, job });
      } catch (e) {
        if (e instanceof Error && /unknown or expired/.test(e.message)) {
          setError("The server restarted and lost this job. Please try again.");
          setPhase({ kind: "ready", file, url, seconds: null });
          return;
        }
      }
      pollRef.current = setTimeout(tick, 2000);
    };
    tick();
  }, []);

  const start = async () => {
    if (phase.kind !== "ready") return;
    const { file, url } = phase;
    setError(null);
    setPhase({ kind: "uploading", file, url, fraction: 0 });
    try {
      const id = await uploadVideo(file, (fraction) => setPhase({ kind: "uploading", file, url, fraction }));
      setPhase({ kind: "processing", file, url, id, job: null });
      poll(id, file, url);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Upload failed.");
      setPhase({ kind: "ready", file, url, seconds: null });
    }
  };

  const reset = () => {
    if (pollRef.current) clearTimeout(pollRef.current);
    if (phase.kind !== "idle") URL.revokeObjectURL(phase.url);
    setPhase({ kind: "idle" });
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const busy = phase.kind === "uploading" || phase.kind === "processing";

  return (
    <section className="rounded-3xl border border-white/10 bg-white/[0.04] p-5 shadow-2xl shadow-indigo-950/40 backdrop-blur sm:p-8">
      <div className="mb-5 flex items-center justify-between gap-3">
        <h2 className="text-lg font-medium">{phase.kind === "done" ? "Your summary" : "Summarise a video"}</h2>
        <ServerBadge state={server} />
      </div>

      {(phase.kind === "idle" || phase.kind === "ready") && (
        <label
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]); }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition focus-within:ring-2 focus-within:ring-indigo-400 ${
            dragging ? "border-indigo-400 bg-indigo-500/10" : "border-white/15 hover:border-indigo-400/60 hover:bg-white/[0.03]"
          }`}
        >
          <input ref={inputRef} type="file" accept="video/*" className="sr-only" onChange={(e) => choose(e.target.files?.[0])} />
          <svg aria-hidden viewBox="0 0 24 24" className="h-10 w-10 text-indigo-300" fill="none" stroke="currentColor" strokeWidth="1.5">
            <path d="M15 10l4.55-2.28A1 1 0 0121 8.62v6.76a1 1 0 01-1.45.9L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
          </svg>
          <span className="mt-3 font-medium">{phase.kind === "ready" ? "Choose a different video" : "Drop a video here or click to choose"}</span>
          <span className="mt-1 text-sm text-slate-400">MP4, MOV or WebM · 6–60 seconds · up to {LIMITS.maxMB} MB</span>
        </label>
      )}

      {phase.kind === "ready" && (
        <div className="mt-6 grid gap-5 sm:grid-cols-[1.4fr_1fr] sm:items-center">
          <video src={phase.url} controls muted playsInline className="aspect-video w-full rounded-xl bg-black object-contain" />
          <div>
            <p className="truncate font-medium" title={phase.file.name}>{phase.file.name}</p>
            <p className="mt-1 text-sm text-slate-400">
              {phase.seconds !== null ? `${phase.seconds.toFixed(1)} s · ` : ""}{mb(phase.file.size)} MB
            </p>
            <button
              type="button"
              onClick={start}
              className="mt-5 w-full rounded-xl bg-gradient-to-r from-indigo-500 to-sky-500 px-5 py-3 font-medium text-white shadow-lg shadow-indigo-900/40 transition hover:brightness-110 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-300"
            >
              Summarise this video
            </button>
          </div>
        </div>
      )}

      {busy && <Progress phase={phase} serverWaking={server !== "ready"} />}

      {phase.kind === "done" && <Result phase={phase} onReset={reset} />}

      {error && (
        <p role="alert" className="mt-5 rounded-xl border border-rose-400/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>
      )}
    </section>
  );
}

function ServerBadge({ state }: { state: "checking" | "ready" | "waking" }) {
  const style = {
    ready: "border-emerald-400/30 bg-emerald-500/10 text-emerald-200",
    waking: "border-amber-400/30 bg-amber-500/10 text-amber-200",
    checking: "border-white/15 bg-white/5 text-slate-300",
  }[state];
  const dot = { ready: "bg-emerald-400", waking: "bg-amber-400 animate-pulse", checking: "bg-slate-400 animate-pulse" }[state];
  const label = { ready: "Server ready", waking: "Server waking up (~1 min)", checking: "Checking server" }[state];
  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs ${style}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  );
}

function Progress({ phase, serverWaking }: { phase: Extract<Phase, { kind: "uploading" | "processing" }>; serverWaking: boolean }) {
  const job = phase.kind === "processing" ? phase.job : null;
  const fraction = phase.kind === "uploading" ? phase.fraction : job?.progress ?? 0;
  const current = job?.status === "running" ? STAGES.indexOf(job.stage) : -1;
  const title =
    phase.kind === "uploading" ? "Uploading" : job?.status === "queued" ? `Waiting in queue (position ${job.queue_position ?? 1})` : job ? job.stage[0].toUpperCase() + job.stage.slice(1) : "Starting";
  return (
    <div className="mt-2">
      <div className="flex items-baseline justify-between">
        <p className="font-medium">{title}</p>
        <p className="font-mono text-sm text-slate-400">{Math.round(fraction * 100)}%</p>
      </div>
      <div className="mt-3 h-2 overflow-hidden rounded-full bg-white/10" role="progressbar" aria-valuenow={Math.round(fraction * 100)} aria-valuemin={0} aria-valuemax={100}>
        <div className="h-full rounded-full bg-gradient-to-r from-indigo-400 to-sky-400 transition-all duration-500" style={{ width: `${Math.max(3, fraction * 100)}%` }} />
      </div>
      <ol className="mt-6 grid grid-cols-2 gap-2 text-sm sm:grid-cols-5">
        {STAGES.map((s, i) => {
          const state = phase.kind === "uploading" || current < 0 ? "todo" : i < current ? "done" : i === current ? "now" : "todo";
          return (
            <li key={s} className={`rounded-lg border px-3 py-2 ${state === "now" ? "border-indigo-400/60 bg-indigo-500/10 text-indigo-100" : state === "done" ? "border-emerald-400/30 text-emerald-200" : "border-white/10 text-slate-500"}`}>
              <span className="mr-1">{state === "done" ? "✓" : i + 1 + "."}</span>
              {s[0].toUpperCase() + s.slice(1)}
            </li>
          );
        })}
      </ol>
      <p className="mt-4 text-sm text-slate-400">
        {serverWaking ? "The free server is waking up; the first video can take an extra minute. " : ""}
        A 60 s video takes about 1–2 minutes on the free CPU server.
      </p>
    </div>
  );
}

function Result({ phase, onReset }: { phase: Extract<Phase, { kind: "done" }>; onReset: () => void }) {
  const { result: r, id, url } = phase;
  const total = Object.values(r.timings).reduce((a, b) => a + b, 0);
  const T = r.input_seconds;
  const stats = [
    { label: "Summary length", value: `${r.summary_seconds.toFixed(1)} s`, sub: `${Math.round((r.summary_seconds / T) * 100)}% of ${T.toFixed(0)} s` },
    { label: "Clips", value: `${r.clips.length}`, sub: `from ${r.shots.length} scenes` },
    { label: "Key frames moved", value: `${r.frames_changed} of ${r.keyframes_final.length}`, sub: `${r.policy_steps} policy step${r.policy_steps === 1 ? "" : "s"}` },
    { label: "Processing time", value: `${total.toFixed(1)} s`, sub: `features ${r.timings.features?.toFixed(1)} s` },
  ];
  return (
    <div>
      <div className="grid gap-5 lg:grid-cols-2">
        <figure>
          <video src={videoUrl(id)} controls autoPlay playsInline className="aspect-video w-full rounded-xl bg-black object-contain ring-1 ring-indigo-400/40" />
          <figcaption className="mt-2 flex items-center justify-between text-sm">
            <span className="text-indigo-200">Summary · {r.summary_seconds.toFixed(1)} s</span>
            <a href={videoUrl(id)} download className="rounded-lg border border-white/15 px-3 py-1 text-slate-200 hover:bg-white/10">Download MP4</a>
          </figcaption>
        </figure>
        <figure>
          <video src={`${url}#t=0.1`} preload="metadata" controls muted playsInline className="aspect-video w-full rounded-xl bg-black object-contain opacity-90" />
          <figcaption className="mt-2 text-sm text-slate-400">Original · {T.toFixed(1)} s</figcaption>
        </figure>
      </div>

      <dl className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
        {stats.map((s) => (
          <div key={s.label} className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
            <dt className="text-xs uppercase tracking-wide text-slate-400">{s.label}</dt>
            <dd className="mt-1 text-xl font-semibold">{s.value}</dd>
            <dd className="text-xs text-slate-500">{s.sub}</dd>
          </div>
        ))}
      </dl>

      <div className="mt-6">
        <h3 className="text-sm font-medium text-slate-300">Where the summary comes from</h3>
        <div className="relative mt-3 h-16 rounded-lg bg-white/[0.04]" aria-label="Shots and key frames on the video timeline">
          {r.shots.map((s, i) => (
            <div
              key={i}
              title={`scene ${fmt(s.start)}–${fmt(s.end)}`}
              className="absolute top-5 bottom-5 rounded-sm bg-white/15"
              style={{ left: `${(s.start / T) * 100}%`, width: `calc(${((s.end - s.start) / T) * 100}% - 2px)` }}
            />
          ))}
          {r.clips.map((c, i) => (
            <div
              key={`c${i}`}
              title={`clip ${c.start.toFixed(1)}–${c.end.toFixed(1)} s · ${c.keyframes} key frame${c.keyframes === 1 ? "" : "s"}`}
              className="absolute top-4 bottom-4 rounded-sm bg-gradient-to-r from-indigo-400 to-sky-400"
              style={{ left: `${(c.start / T) * 100}%`, width: `max(3px, ${((c.end - c.start) / T) * 100}%)` }}
            />
          ))}
          {r.keyframes_start.map((t, i) => (
            <div key={`s${i}`} title={`start frame ${t.toFixed(1)} s`} className="absolute top-1 h-3 w-0.5 bg-slate-500" style={{ left: `${(t / T) * 100}%` }} />
          ))}
          {r.keyframes_final.map((t, i) => (
            <div key={`f${i}`} title={`final key frame ${t.toFixed(1)} s`} className="absolute bottom-1 h-3 w-0.5 bg-amber-300" style={{ left: `${(t / T) * 100}%` }} />
          ))}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <span className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-4 rounded-sm bg-gradient-to-r from-indigo-400 to-sky-400" />clip in summary</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-2.5 w-4 rounded-sm bg-white/15" />scene (shot)</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-3 w-0.5 bg-slate-500" />random start frame</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-3 w-0.5 bg-amber-300" />key frame after PRLVS</span>
          </span>
          <span className="font-mono">0:00 – {fmt(T)}</span>
        </div>
      </div>

      <button type="button" onClick={onReset} className="mt-6 rounded-xl border border-indigo-400/40 px-5 py-2.5 text-sm font-medium text-indigo-100 hover:bg-indigo-500/10">
        Summarise another video
      </button>
    </div>
  );
}
