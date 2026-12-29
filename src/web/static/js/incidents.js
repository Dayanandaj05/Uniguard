// Incidents: the list on the left, the chosen incident with its evidence and review buttons beside it.
import { api, clockTime, dayTime, h, person, toast } from "./dom.js";
import { action, headline, pair, subject, why } from "./words.js";

const screen = () => document.getElementById("screen-incidents");
const FILTERS = [
  ["", "All incidents"],
  ["review:unreviewed", "Waiting for review"], ["review:confirmed", "Confirmed"], ["review:false alarm", "False alarm"],
  ["level:Critical", "Critical only"], ["level:Potential", "Potential only"], ["level:Watch", "Watch only"],
  ...["Violence", "Distress", "Suspicious activity", "Zone entry", "Loitering", "After hours", "Object left", "Object removed"]
    .map((name) => [`module:${name}`, name]),
];
let filter = "";
let chosen = null;           // the incident shown on the right
let request = 0;             // only the newest drawing may write to the screen

const state = (r) => (r.review === "confirmed" ? "Confirmed" : r.review === "false alarm" ? "False alarm" : "Waiting for review");

function listPane(rows) {
  return h("div", { class: "i-list" },
    h("h1", { class: "visually-hidden" }, "Incidents"),
    h("label", {}, h("span", { class: "visually-hidden" }, "Show"),
      h("select", { id: "filter", onchange: (e) => { filter = e.target.value; chosen = null; draw(); } },
        FILTERS.map(([value, text]) => h("option", { value, selected: filter === value }, text)))),
    rows.length === 0
      ? h("p", { class: "muted pad" }, filter ? "No incident matches this filter." : "No incidents yet. They appear here as they happen.")
      : h("ul", {}, rows.map((r) => h("li", {}, h("a", { href: `#incident/${r.id}`, class: `${r.level.toLowerCase()} ${r.review ? "done" : "waiting"}`,
        "aria-current": r.id === chosen ? "true" : null },
        r.evidence.key_frame ? h("img", { src: `/api/incidents/${r.id}/file/key_frame`, alt: "" }) : h("span", { class: "thumb" }),
        h("span", {}, h("strong", {}, headline(r)), h("span", { class: "num" }, `${clockTime(r.started).slice(0, 5)}, ${r.camera}`),
          h("span", { class: "state" }, `${r.level}. ${state(r)}`)))))));
}

async function send(id, path, body, done) {
  try {
    await api(`/api/incidents/${id}/${path}`, body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : { method: "POST" });
    toast(done);
    await draw();
  } catch (error) {
    toast(error.message);
  }
}

function figure(row, name, caption) {
  if (!row.evidence[name]) return null;
  if (!row.files[name]) return h("p", { class: "muted" }, `${caption}: deleted to save space.`);
  const src = `/api/incidents/${row.id}/file/${name}`;
  if (name === "clip") return h("video", { src, controls: true, preload: "metadata" });
  return h("figure", {}, h("img", { src, alt: caption }), h("figcaption", {}, caption));
}

function happened(row) {
  const raised = row.peak_score === null ? "Alert raised by a rule."
    : row.threshold === null ? "Alert raised."
      : `Alert raised. Highest score ${pair(row.peak_score, row.threshold)[0]}, limit ${pair(row.peak_score, row.threshold)[1]}.`;
  const events = [[row.started, raised, row.level.toLowerCase()]];
  if (row.acknowledged_at) events.push([row.acknowledged_at, "Acknowledged."]);
  events.push([row.ended, row.status === "open" ? "Still going on." : `Last seen. ${state(row)}.`]);
  return h("ol", { class: "events" }, events.map(([at, text, level]) =>
    h("li", { class: level || "" }, h("span", { class: "num" }, clockTime(at)), h("span", {}, text))));
}

function detailPane(row) {
  if (!row) return h("div", { class: "i-detail" }, h("p", { class: "muted" }, "Nothing to show."));
  const waiting = Object.keys(row.evidence).length === 0;
  const names = row.module === "Violence" || (row.person && row.person !== "None") ? `, ${subject(row).toLowerCase()}` : "";
  const fact = (name, value) => [h("dt", {}, name), h("dd", {}, value)];
  const verdict = (value, label, saved, extra) => h("button", { type: "button", class: extra, "aria-pressed": String(row.review === value),
    onclick: () => send(row.id, "review", { verdict: value, reviewer: localStorage.getItem("reviewer") || "" }, saved) }, label);
  return h("div", { class: "i-detail" },
    h("header", {}, h("h2", {}, `${headline(row)}${names}`),
      h("p", { class: "num muted" }, `${clockTime(row.started)} to ${clockTime(row.ended)}, ${row.camera}`)),
    h("div", { class: "i-body" },
      h("div", { class: "i-evidence" },
        waiting ? h("p", { class: "muted" }, "The evidence is still being recorded. It is ready a few seconds after the alert.") : null,
        figure(row, "clip", "Clip from 5 seconds before to 5 seconds after the alert"),
        waiting ? h("button", { type: "button", onclick: () => draw() }, "Check again") : null,
        h("h3", {}, "Why it was flagged"),
        h("p", {}, why(row)),
        h("div", { class: "shots" }, figure(row, "key_frame", "Key moment"), figure(row, "person", "Person"), figure(row, "person2", "Second person"),
          figure(row, "heatmap", "Where the violence model looked"))),
      h("div", { class: "i-side" },
        h("h3", {}, "What happened"),
        happened(row),
        h("p", {}, action(row)),
        h("label", { class: "reviewer" }, "Your name", h("input", { type: "text", id: "reviewer", maxlength: "60",
          value: localStorage.getItem("reviewer") || "", oninput: (e) => localStorage.setItem("reviewer", e.target.value) })),
        h("div", { class: "decide" },
          verdict("confirmed", "Confirm", "Saved as confirmed.", "primary"),
          verdict("false alarm", "False alarm", "Saved as a false alarm.", "")),
        h("p", {}, h("button", { type: "button", class: "text", disabled: Boolean(row.acknowledged_at),
          onclick: () => send(row.id, "acknowledge", null, "Acknowledged.") }, row.acknowledged_at ? "Acknowledged" : "Acknowledge")),
        h("p", {}, h("a", { href: `/api/incidents/${row.id}/export`, download: `incident-${row.id}.json` }, "Export record")),
        h("p", { class: "note" }, "A review is saved with the incident. It never changes a model or a limit by itself."),
        h("details", {}, h("summary", {}, "Details"), h("dl", {},
          fact("Level", row.level),
          row.reliability ? fact("How reliable", row.reliability) : [],
          fact("Who", row.module === "Violence" ? `${subject(row)} (by hiding people and scoring again)` : `${person(row.person)} (${row.attribution})`),
          fact("Model reason", row.reason),
          fact("Started", dayTime(row.started)),
          fact("Telegram", row.notified || "No message"),
          fact("Model set", row.model_version),
          fact("Review", row.review ? `${row.review}, by ${row.reviewer || "not named"}` : "Not reviewed"))))));
}

async function draw() {
  const mine = ++request;
  const [key, value] = filter.split(":");
  let rows;
  let row = null;
  let problem = null;
  try {
    rows = await api(`/api/incidents${key ? `?${new URLSearchParams({ [key]: value })}` : ""}`);
    if (chosen === null && rows.length) chosen = rows[0].id;
    if (chosen !== null) row = await api(`/api/incidents/${chosen}`);
  } catch (error) {
    problem = error.message;
  }
  if (mine !== request) return;
  const focused = document.activeElement?.id;
  if (problem) {
    screen().replaceChildren(listPane(rows || []), h("div", { class: "i-detail" }, h("p", {}, problem)));
  } else {
    screen().replaceChildren(listPane(rows), detailPane(row));
  }
  if (focused) document.getElementById(focused)?.focus();
}

export function showList() {
  return draw();
}

export function showOne(id) {
  chosen = id;
  return draw();
}
