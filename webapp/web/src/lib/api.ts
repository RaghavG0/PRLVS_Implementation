export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");

export const LIMITS = { maxSeconds: 60, minSeconds: 6, maxMB: 50 };

export type Shot = { start: number; end: number; score: number; chosen: boolean };

export type Clip = { start: number; end: number; keyframes: number };

export type SummaryResult = {
  input_seconds: number;
  sampled_frames: number;
  shots: Shot[];
  clips: Clip[];
  keyframes_start: number[];
  keyframes_final: number[];
  frames_changed: number;
  policy_steps: number;
  summary_seconds: number;
  budget: number;
  timings: Record<string, number>;
};

export type JobStatus = {
  id: string;
  status: "queued" | "running" | "done" | "error";
  stage: string;
  progress: number;
  result: SummaryResult | null;
  error: string | null;
  queue_position?: number;
};

export async function health(signal?: AbortSignal): Promise<boolean> {
  const r = await fetch(`${API_URL}/api/health`, { signal, cache: "no-store" });
  return r.ok;
}

/** Upload with progress (fetch has no upload progress, so this uses XMLHttpRequest). */
export function uploadVideo(file: File, onProgress: (fraction: number) => void): Promise<string> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_URL}/api/jobs`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: { id?: string; detail?: string } = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {}
      if (xhr.status === 202 && body.id) resolve(body.id);
      else reject(new Error(body.detail ?? `Upload failed (HTTP ${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error("Could not reach the server. Check your connection and try again."));
    xhr.send(form);
  });
}

export async function getJob(id: string): Promise<JobStatus> {
  const r = await fetch(`${API_URL}/api/jobs/${id}`, { cache: "no-store" });
  const body = await r.json();
  if (!r.ok) throw new Error(body.detail ?? `HTTP ${r.status}`);
  return body as JobStatus;
}

export const videoUrl = (id: string) => `${API_URL}/api/jobs/${id}/video`;
