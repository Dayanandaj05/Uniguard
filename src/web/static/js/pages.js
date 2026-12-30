// System: a read-only screen of what is running.
import { api, h } from "./dom.js";

const table = (heads, rows) => h("div", { class: "scroll" }, h("table", {},
  h("thead", {}, h("tr", {}, heads.map((t) => h("th", { scope: "col" }, t)))),
  h("tbody", {}, rows.map((cells) => h("tr", {}, cells.map((c) => h("td", {}, c)))))));
const pairs = (entries) => h("dl", { class: "pairs" }, entries.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, String(v))]));

// Settings are named as in the config files; here they are read by a person.
const NAMES = { fall_video: "falls, video model (decides)", fall: "falls, body-point model", close_after_s: "close after quiet (seconds)", watch_modules: "only watched, never an alarm",
  send: "messages really sent", min_level: "lowest level messaged", max_per_hour: "most messages an hour",
  opening_seconds: "first looks after (seconds)", stride_seconds: "new window every (seconds)", seconds: "window length (seconds)", min_frames: "fewest frames in a window",
  before_s: "clip before alert (seconds)", after_s: "clip after alert (seconds)", fps: "clip frames per second",
  width: "clip width (pixels)", jpeg_quality: "picture quality (0 to 100)", offline_after_s: "offline after no picture (seconds)",
  delayed_after_s: "late after (seconds)", frozen_after_s: "frozen after (seconds)", frozen_diff: "frozen if change below",
  black_after_s: "black after (seconds)", black_level: "black if brightness below", reconnect_first_s: "first reconnect wait (seconds)",
  reconnect_max_s: "longest reconnect wait (seconds)", read_timeout_s: "give up reading after (seconds)" };
const words = (text) => NAMES[text] || text.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const value = (v) => (Array.isArray(v) ? v.join(", ") : typeof v === "boolean" ? (v ? "yes" : "no")
  : typeof v === "number" ? +v.toFixed(3) : v);

async function load(id, title, path, build) {
  const screen = document.getElementById(id);
  try {
    screen.replaceChildren(h("h1", {}, title), ...build(await api(path)).filter(Boolean));
  } catch (error) {
    screen.replaceChildren(h("h1", {}, title), h("p", {}, error.message));
  }
}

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
