// Upload a recording, follow its progress, then jump to the flagged moments.
import { api, chip, h, toast } from "./dom.js";
import { headline, plain } from "./words.js";

const screen = () => document.getElementById("screen-review");
const STAGES = { tracking: "Finding and following people", models_loaded: "Loading the models",
  scoring: "Scoring 5-second windows", annotated_video: "Writing the annotated video", evidence: "Saving the evidence",
  scene: "Looking at the whole recording (scene model)" };
let timer = null;
let jobId = null;
let chosen = null;      // the file picked but not yet sent
let sending = false;

const stamp = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

export function stop() {
  clearTimeout(timer);
  timer = null;
}

async function upload() {
  if (!chosen || sending) return;    // a double click sends the file once
  sending = true;
  document.getElementById("r-go").disabled = true;
  const body = new FormData();
  body.append("file", chosen);
  try {
    const job = await api("/api/recordings", { method: "POST", body });
    jobId = job.id;
    chosen = null;
  } catch (error) {
    toast(error.message);
  }
  sending = false;
  await show();
}

async function cancel(id) {
  try {
    await api(`/api/recordings/${id}/cancel`, { method: "POST" });
    toast("Cancelled.");
  } catch (error) {
    toast(error.message);
  }
  await show();
}

function form(busy, running) {
  const input = h("input", { type: "file", id: "r-file", accept: ".mp4,.avi,.mov,.mkv,video/*", disabled: busy || running,
    onchange: (e) => { chosen = e.target.files[0] || null; document.getElementById("r-go").disabled = !chosen; } });
  return h("div", { class: "drop" },
    h("label", { for: "r-file" }, "Video file"), input,
    h("button", { type: "button", class: "primary", id: "r-go", disabled: busy || running || !chosen, onclick: upload }, "Review this video"));
}

function scenePanel(r, jump) {
  if (r.scene_error) return h("div", { class: "block" }, h("h2", {}, "Whole recording"), h("p", {}, r.scene_error));
  const s = r.scene;
  if (!s) return null;
  return h("div", { class: "block" },
    h("h2", {}, s.anomalous ? "Whole recording: worth reviewing" : "Whole recording: looks like normal footage"),
    h("p", { class: "num" }, `Scene score ${s.score.toFixed(2)}; recordings from ${s.threshold.toFixed(2)} are marked for review.`),
    h("h3", { class: "block" }, "Segments to review"),
    h("p", { class: "note" }, `The highest-scoring of 32 equal segments (${s.segment_seconds} s each). They are places to look, not proven times of an event.`),
    h("div", { class: "segments" }, s.segments.map((g) => h("button", { type: "button", onclick: () => jump(g.start) },
      `${stamp(g.start)} to ${stamp(g.end)}`, h("span", { class: "muted num" }, ` score ${g.score.toFixed(2)}`)))),
    h("p", { class: "note" }, r.scene_offline || ""));
}

function results(job) {
  const r = job.result;
  const video = r.has_video ? h("video", { src: `/api/recordings/${job.id}/file/annotated.mp4`, controls: true, preload: "metadata" }) : null;
  const jump = (seconds) => { if (video) { video.currentTime = seconds; video.play().catch(() => {}); } };
  return h("div", { class: "review" },
    h("div", {}, video || h("p", { class: "muted" }, "The annotated video has been deleted."), scenePanel(r, jump)),
    h("div", { class: "moments" },
      h("h2", {}, r.moments.length ? `${r.moments.length} flagged ${r.moments.length === 1 ? "moment" : "moments"}` : "Nothing flagged"),
      r.moments.length ? null : h("p", { class: "muted" }, "No score crossed an alert threshold. That does not prove nothing happened."),
      r.duration < 5 ? h("p", {}, "This recording is shorter than one 5-second window, so very little can be concluded from it.") : null,
      r.moments.map((m) => h("button", { type: "button", onclick: () => jump(m.seconds) },
        chip(m.level), ` ${headline(m)} at ${stamp(m.seconds)}`, h("br"), h("span", { class: "muted" }, plain(m.reason)))),
      h("p", { class: "note" }, `${r.windows.length} ${r.windows.length === 1 ? "window" : "windows"} of up to 5 seconds over ${stamp(r.duration)}.`)));
}

export async function show() {
  stop();
  let list;
  try {
    list = await api("/api/recordings");
    if (!jobId && list.jobs.length) jobId = list.jobs[0].id;
  } catch (error) {
    screen().replaceChildren(h("h1", {}, "Review a recording"), h("p", {}, error.message));
    return;
  }
  let job = null;
  if (jobId) job = await api(`/api/recordings/${jobId}`).catch(() => null);
  const running = job && job.state === "running";
  const parts = [h("h1", {}, "Review a recording")];
  if (list.camera_busy) {
    parts.push(h("p", { class: "note" }, "A camera is being watched, so recordings cannot be reviewed now: it would slow the live view. "
      + "Stop UniGuard and start it without a source (scripts/live.sh) to review recordings."));
  }
  parts.push(form(list.camera_busy, running));
  if (running) {
    parts.push(h("div", { class: "block", role: "status" },
      h("h2", {}, job.name),
      h("p", {}, `${STAGES[job.stage] || "Working"} (step ${Math.min(job.done_stages + 1, job.stage_count)} of ${job.stage_count}, ${Math.round(job.seconds)} s)`),
      h("progress", { max: 1, value: job.progress }),
      h("div", { class: "actions" }, h("button", { type: "button", id: "r-cancel", onclick: () => cancel(job.id) }, "Cancel"))));
  } else if (job && job.state === "failed") {
    parts.push(h("div", { class: "block" }, h("h2", {}, job.name), h("p", {}, job.error)));
  } else if (job && job.state === "cancelled") {
    parts.push(h("p", { class: "block muted" }, `The review of ${job.name} was cancelled.`));
  } else if (job && job.result) {
    parts.push(h("h2", { class: "block" }, job.name), results(job));
  }
  const focused = document.activeElement && document.activeElement.id;
  screen().replaceChildren(...parts);
  if (focused) document.getElementById(focused)?.focus();    // the screen is rebuilt every second while running
  if (running && !screen().hidden) timer = setTimeout(show, 1000);
}
