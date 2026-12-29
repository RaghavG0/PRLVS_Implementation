import Summarizer from "@/components/Summarizer";

const STEPS = [
  { n: "1", title: "Sample", body: "FFmpeg keeps about 2 frames per second: a 60 s clip becomes ~120 frames." },
  { n: "2", title: "Features", body: "GoogLeNet (ONNX Runtime) turns each frame into a 1024-number vector, the same features PRLVS was trained on." },
  { n: "3", title: "Scenes", body: "Kernel temporal segmentation splits the video into scenes (shots) of about 5 s where the content changes." },
  { n: "4", title: "PRLVS", body: "Two LSTM policies edit 10 key frames: one picks a frame, the other moves it left or right." },
  { n: "5", title: "Select", body: "Each group of nearby key frames becomes a short clip centred on it, inside its scene; groups with more key frames go first, up to 15% of the video's length." },
  { n: "6", title: "Render", body: "FFmpeg cuts the clips and joins them in time order into an H.264 MP4 that plays in any browser." },
];

export default function Home() {
  return (
    <div className="relative overflow-hidden">
      <div aria-hidden className="pointer-events-none absolute inset-x-0 -top-40 h-[480px] bg-[radial-gradient(ellipse_at_top,rgba(99,102,241,0.35),transparent_60%)]" />
      <main className="relative mx-auto max-w-5xl px-5 pb-20 pt-14 sm:pt-20">
        <header className="mb-10 text-center">
          <span className="inline-flex items-center gap-2 rounded-full border border-indigo-400/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-200">
            Reinforcement learning · Information Sciences 2024
          </span>
          <h1 className="mt-5 text-4xl font-semibold tracking-tight sm:text-5xl">
            Turn a 1-minute video into a{" "}
            <span className="bg-gradient-to-r from-indigo-300 via-sky-300 to-emerald-300 bg-clip-text text-transparent">9-second summary</span>
          </h1>
          <p className="mx-auto mt-4 max-w-2xl text-base text-slate-400 sm:text-lg">
            Upload a clip of 6–60 seconds. PRLVS, a progressive reinforcement-learning summariser reproduced on the SumMe
            benchmark, picks key frames, and short clips around them are joined into a summary of at most 15% of the length.
          </p>
        </header>

        <Summarizer />

        <section className="mt-16">
          <h2 className="text-center text-2xl font-semibold">How it works</h2>
          <p className="mx-auto mt-2 max-w-2xl text-center text-sm text-slate-400">
            The same pipeline the model was evaluated with, running on a small CPU server.
          </p>
          <ol className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {STEPS.map((s) => (
              <li key={s.n} className="rounded-2xl border border-white/10 bg-white/[0.03] p-5">
                <div className="flex items-center gap-3">
                  <span className="grid h-8 w-8 place-items-center rounded-full bg-indigo-500/15 font-mono text-sm text-indigo-200">{s.n}</span>
                  <h3 className="font-medium">{s.title}</h3>
                </div>
                <p className="mt-3 text-sm leading-relaxed text-slate-400">{s.body}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="mt-12 rounded-2xl border border-amber-400/20 bg-amber-400/5 p-5 text-sm leading-relaxed text-amber-100/90">
          <h2 className="font-medium text-amber-200">An honest note on the model</h2>
          <p className="mt-2">
            In 5-fold cross-validation on SumMe, this PRLVS model scored 36.0% F-score, the same as the random key frames it
            starts from (35.7%), and below the 46.3% the paper reports. The policy usually moves only a few of its 10 frames.
            This site shows the whole pipeline running end to end; the result panel shows how much the policy changed for
            your video.{" "}
            <a className="underline decoration-amber-300/50 underline-offset-2 hover:text-white" href="https://github.com/RaghavG0/PRLVS_Implementation" target="_blank" rel="noopener noreferrer">
              Code, experiments and report
            </a>
            .
          </p>
        </section>

        <footer className="mt-10 text-center text-xs text-slate-500">
          Videos are processed on the server and deleted within an hour. The free server sleeps when idle; the first request can take about a minute.
        </footer>
      </main>
    </div>
  );
}
