// The incident list with filters, and one incident with its evidence and review buttons.
import { api, chip, clockTime, dayTime, h, person, toast } from "./dom.js";
import { action, headline } from "./words.js";

// two decimals, but never round a score just under 1 up to 1.00
const exact = (v) => v.toFixed(v > 0.99 && v < 1 ? 4 : 2);
const screen = () => document.getElementById("screen-incidents");
const filters = { module: "", level: "", review: "" };

function select(name, label, options) {
  const el = h("select", { id: `f-${name}`, onchange: (e) => { filters[name] = e.target.value; showList(); } },
    options.map(([value, text]) => h("option", { value, selected: filters[name] === value }, text)));
  return h("label", {}, `${label} `, el);
}

export async function showList() {
  const query = new URLSearchParams(Object.entries(filters).filter(([, v]) => v)).toString();
  let rows;
  try {
    rows = await api(`/api/incidents?${query}`);
  } catch (error) {
    screen().replaceChildren(h("h1", {}, "Incidents"), h("p", {}, error.message));
    return;
  }
  const focused = document.activeElement && document.activeElement.id;
  screen().replaceChildren(
    h("h1", {}, "Incidents"),
    h("div", { class: "filters" },
      select("module", "Type", [["", "All"], ["Violence", "Violence"], ["Distress", "Distress"], ["Suspicious activity", "Suspicious activity"], ["Zone entry", "Zone entry"], ["Loitering", "Loitering"],
        ["After hours", "After hours"], ["Object left", "Object left"], ["Object removed", "Object removed"]]),
      select("level", "Level", [["", "All"], ["Critical", "Critical"], ["Potential", "Potential"], ["Watch", "Watch"]]),
      select("review", "Review", [["", "All"], ["unreviewed", "Not reviewed"], ["confirmed", "Confirmed"], ["false alarm", "False alarm"]])),
    rows.length === 0
      ? h("p", { class: "muted" }, query ? "No incident matches these filters." : "No incidents yet. They appear here as they happen.")
      : h("div", { class: "scroll" }, h("table", { class: "rows" },
        h("thead", {}, h("tr", {}, ["Level", "What", "When", "Where", "Who", "Review"].map((t) => h("th", { scope: "col" }, t)))),
        h("tbody", {}, rows.map((r) => h("tr", {},
          h("td", {}, chip(r.level)), h("td", {}, h("a", { href: `#incident/${r.id}` }, headline(r))),
          h("td", { class: "num" }, dayTime(r.started)), h("td", {}, r.camera), h("td", {}, person(r.person)),
          h("td", {}, r.review || "Not reviewed")))))));
  if (focused) document.getElementById(focused)?.focus();
}

async function send(id, path, body, done) {
  try {
    await api(`/api/incidents/${id}/${path}`, body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : { method: "POST" });
    toast(done);
    await showOne(id);
  } catch (error) {
    toast(error.message);
  }
}

function evidence(row, name, caption) {
  if (!row.evidence[name]) return null;
  if (!row.files[name]) return h("p", { class: "muted" }, `${caption}: deleted to save space.`);
  const src = `/api/incidents/${row.id}/file/${name}`;
  if (name === "clip") return h("figure", {}, h("video", { src, controls: true, preload: "metadata" }), h("figcaption", {}, caption));
  return h("figure", {}, h("img", { src, alt: caption }), h("figcaption", {}, caption));
}

export async function showOne(id) {
  let row;
  try {
    row = await api(`/api/incidents/${id}`);
  } catch (error) {
    screen().replaceChildren(h("p", {}, h("a", { href: "#incidents" }, "Back to incidents")), h("p", {}, error.message));
    return;
  }
  const waiting = Object.keys(row.evidence).length === 0;
  const score = row.peak_score === null ? "Rule, no score"
    : `${exact(row.peak_score)}${row.threshold === null ? "" : ` (alert from ${exact(row.threshold)})`}`;
  screen().replaceChildren(
    h("p", {}, h("a", { href: "#incidents" }, "Back to incidents")),
    h("h1", {}, `${headline(row)}, ${clockTime(row.started)}`),
    h("div", { class: "detail" },
      h("div", {},
        waiting ? h("p", { class: "muted" }, "The evidence is still being recorded. It is ready a few seconds after the alert.") : null,
        evidence(row, "clip", "Clip from 5 seconds before to 5 seconds after the alert"),
        h("div", { class: "shots" },
          evidence(row, "key_frame", "Key moment"), evidence(row, "person", "Person"),
          evidence(row, "heatmap", "Where the violence model looked")),
        waiting ? h("button", { type: "button", onclick: () => showOne(id) }, "Check again") : null),
      h("div", {},
        h("div", { class: "panel" },
          chip(row.level),
          h("p", {}, action(row)),
          h("dl", {},
            h("dt", {}, "Reason"), h("dd", {}, row.reason),
            h("dt", {}, "Highest score"), h("dd", { class: "num" }, score),
            ...(row.reliability ? [h("dt", {}, "How reliable"), h("dd", {}, row.reliability)] : []),
            h("dt", {}, "Who"), h("dd", {}, `${person(row.person)} (${row.attribution})`),
            h("dt", {}, "Where"), h("dd", {}, row.camera),
            h("dt", {}, "Started"), h("dd", { class: "num" }, dayTime(row.started)),
            h("dt", {}, "Last seen"), h("dd", { class: "num" }, dayTime(row.ended)),
            h("dt", {}, "State"), h("dd", {}, row.status === "open" ? "Still open" : "Closed"),
            h("dt", {}, "Telegram"), h("dd", {}, row.notified || "No message"),
            h("dt", {}, "Model set"), h("dd", {}, row.model_version),
            h("dt", {}, "Acknowledged"), h("dd", { class: "num" }, row.acknowledged_at ? dayTime(row.acknowledged_at) : "Not yet"),
            h("dt", {}, "Review"), h("dd", {}, row.review || "Not reviewed")),
          h("div", { class: "actions" },
            h("button", { type: "button", disabled: Boolean(row.acknowledged_at), onclick: () => send(id, "acknowledge", null, "Acknowledged.") }, "Acknowledge"),
            h("button", { type: "button", "aria-pressed": String(row.review === "confirmed"), onclick: () => send(id, "review", { verdict: "confirmed" }, "Saved as confirmed.") }, "Confirm"),
            h("button", { type: "button", "aria-pressed": String(row.review === "false alarm"), onclick: () => send(id, "review", { verdict: "false alarm" }, "Saved as a false alarm.") }, "False alarm")),
          h("p", { class: "note" }, "A review is saved with the incident. It never changes a model or a threshold by itself.")))));
}
