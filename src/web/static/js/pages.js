// Performance and System: read-only screens of measured figures and of what is running.
import { api, h } from "./dom.js";

const percent = (row, key) => (typeof row[key] === "number" ? `${(100 * row[key]).toFixed(1)}%` : "not measured");
const table = (heads, rows) => h("div", { class: "scroll" }, h("table", {},
  h("thead", {}, h("tr", {}, heads.map((t) => h("th", { scope: "col" }, t)))),
  h("tbody", {}, rows.map((cells) => h("tr", {}, cells.map((c) => h("td", {}, c)))))));
const pairs = (entries) => h("dl", { class: "pairs" }, entries.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, String(v))]));

// Clips are judged one by one; rules and long footage are judged in alerts per hour.
const unseenText = (row) => (typeof row.false_per_hour !== "number"
  ? `${row.category}: ${percent(row, "recall")} of events caught and ${percent(row, "false_alarm_rate")} false alarms${typeof row.accuracy === "number" ? ` (accuracy ${percent(row, "accuracy")})` : ""}, on ${row.clips} clips of ${row.set}.`
  : `${row.category}: ${typeof row.recall === "number" ? `${percent(row, "recall")} of ${row.events} events caught and ` : ""}${row.false_per_hour.toFixed(1)} false alerts an hour, in ${row.hours.toFixed(1)} hours of ${row.set}.`);

async function load(id, title, path, build) {
  const screen = document.getElementById(id);
  try {
    screen.replaceChildren(h("h1", {}, title), ...build(await api(path)).filter(Boolean));
  } catch (error) {
    screen.replaceChildren(h("h1", {}, title), h("p", {}, error.message));
  }
}

// The demo shows one short table; the full page is one click below it.
const short = (row) => [row.category, row.set.split(/[,(:]/)[0].trim().replace(/^./, (c) => c.toUpperCase()),
  row.clips ? `${row.clips} clips` : `${row.hours.toFixed(1)} hours`, percent(row, "recall"),
  row.false_per_hour === undefined ? percent(row, "false_alarm_rate") : `${row.false_per_hour.toFixed(1)} an hour`];
export const performance = () => load("screen-performance", "Performance", "/api/performance", (p) => (document.body.classList.contains("demo-mode") && !p.problem
  ? [table(["Detection", "Tested on", "Amount", "Caught", "False alarms"], p.unseen.map(short)),
    h("details", { class: "block" }, h("summary", {}, "Full results and limits"), ...full(p))]
  : full(p)));

const full = (p) => [
  h("p", { class: "note" }, "Offline results on recorded sets, for the models and thresholds in use. They are not measurements of this camera. Unless a section says otherwise, the sets had been used before these numbers were taken."),
  p.problem ? h("p", {}, p.problem) : null,
  (p.unseen || []).length ? h("div", { class: "block" },
    h("h2", {}, "On footage kept apart from training"),
    h("p", {}, "Scored after every model and threshold was fixed. A set used more than once says so. This is the better guide to a new place."),
    ...p.unseen.map((row) => h("p", { class: "unseen" }, h("strong", {}, unseenText(row).split(", ")[0]), unseenText(row).slice(unseenText(row).split(", ")[0].length)))) : null,
  (p.functions || []).length ? h("div", { class: "block" },
    h("h2", {}, "What each function can be trusted with"),
    h("p", { class: "note" }, "Proven: met its target on footage kept aside. Partial: works, target not met. Simulated only: tested on computer-made scenes. Not working: do not rely on it."),
    table(["Function", "Status", "What is missing"], p.functions.map((x) => [x.name, x.status.charAt(0) + x.status.slice(1).toLowerCase(), x.gap]))) : null,
  ...p.in_use.map((row) => h("div", { class: "block" },
    h("h2", {}, `${row.category}: development figures, better than in a new place`),
    h("div", { class: "figures" },
      [["recall", "of events caught"], ["false_alarm_rate", "false alarms on normal clips"], ["accuracy", "accuracy"]]
        .map(([key, label]) => h("div", {}, h("strong", {}, percent(row, key)), label))),
    h("p", { class: "note" }, `${row.model}. ${row.dataset}, ${row.n} clips: ${row.protocol}. Live threshold ${row.threshold.toFixed(3)}.`),
    row.as_live ? h("p", { class: "as-live" }, `The figures above judge each clip as a whole. Judged in 5-second windows, as the camera view does, the same model on the same clips catches ${percent(row.as_live, "recall")} and raises false alarms on ${percent(row.as_live, "false_alarm_rate")} of normal clips. Expect this, not the figures above.`) : null)),
  h("details", { class: "block" },
    h("summary", {}, "Other measured models (not in use here)"),
    table(["Category", "Model", "Dataset", "Clips", "Protocol", "Accuracy", "Recall", "False alarms"],
      p.other.map((r) => [r.category, r.model, r.dataset, r.n, r.protocol, percent(r, "accuracy"), percent(r, "recall"), percent(r, "false_alarm_rate")]))),
  h("details", { class: "block" },
    h("summary", {}, "What the three source papers report (their own protocols, not comparable)"),
    table(["Paper", "Dataset", "Reported"], p.papers.map((x) => [x.paper, x.dataset, x.reported]))),
  h("p", { class: "note" }, `Source file: ${p.source}`),
];

// Settings are named as in the config files; here they are read by a person.
const NAMES = { fall_video: "falls, video model (decides)", fall: "falls, body-point model", close_after_s: "close after quiet (seconds)", watch_modules: "only watched, never an alarm",
  send: "messages really sent", min_level: "lowest level messaged", max_per_hour: "most messages an hour",
  stride_seconds: "new window every (seconds)", seconds: "window length (seconds)", min_frames: "fewest frames in a window",
  before_s: "clip before alert (seconds)", after_s: "clip after alert (seconds)", fps: "clip frames per second",
  width: "clip width (pixels)", jpeg_quality: "picture quality (0 to 100)", offline_after_s: "offline after no picture (seconds)",
  delayed_after_s: "late after (seconds)", frozen_after_s: "frozen after (seconds)", frozen_diff: "frozen if change below",
  black_after_s: "black after (seconds)", black_level: "black if brightness below", reconnect_first_s: "first reconnect wait (seconds)",
  reconnect_max_s: "longest reconnect wait (seconds)", read_timeout_s: "give up reading after (seconds)" };
const words = (text) => NAMES[text] || text.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const value = (v) => (Array.isArray(v) ? v.join(", ") : typeof v === "boolean" ? (v ? "yes" : "no")
  : typeof v === "number" ? +v.toFixed(3) : v);

export const system = () => load("screen-system", "System", "/api/system", (s) => [
  h("div", { class: "block" }, h("h2", {}, "Camera"),
    pairs([["Name", s.camera], ["Source", s.source || "none"], ["State", s.state],
      ["Running for", s.uptime_s === null ? "not running" : `${Math.round(s.uptime_s)} s`]])),
  h("div", { class: "block" }, h("h2", {}, "Models loaded"), pairs(Object.entries(s.models))),
  h("div", { class: "block" }, h("h2", {}, "Workers"),
    Object.keys(s.workers).length ? table(["Part", "Running", "Restarts", "Last error"],
      Object.entries(s.workers).map(([k, w]) => [k, w.alive ? "Yes" : "No", w.restarts, w.last_error || "none"]))
      : h("p", { class: "muted" }, "No camera is running.")),
  h("div", { class: "block" }, h("h2", {}, "Speed"),
    Object.keys(s.speed).length ? table(["Step", "Typical", "Slowest 5% from"],
      Object.entries(s.speed).map(([k, v]) => [k, `${v.typical_s.toFixed(3)} s`, `${v.slow_s.toFixed(3)} s`]))
      : h("p", { class: "muted" }, "Nothing measured yet."),
    pairs([...Object.entries(s.counts).map(([k, v]) => [words(k), v]),
      ...Object.entries(s.dropped).map(([k, v]) => [`Dropped before ${k}`, v])])),
  h("div", { class: "block" }, h("h2", {}, "Storage"),
    pairs([["Used", `${s.storage.used_mb} MB of ${s.storage.limit_mb} MB`], ["Evidence kept for", `${s.storage.keep_days} days`]])),
  h("div", { class: "block" }, h("h2", {}, "Alert settings (read only)"),
    h("p", { class: "note" }, "Change them in configs/live.yaml and the model file, then restart."),
    ...Object.entries(s.settings).map(([name, values]) => h("div", {}, h("h3", {}, words(name)),
      pairs(Object.entries(values).map(([k, v]) => [words(k), value(v)]))))),
  h("div", { class: "block" }, h("h2", {}, "How each source paper is used"),
    table(["Paper", "In this system"], s.papers.map((p) => [p.paper, p.use]))),
]);
