// Camera setup: draw zones on a still from the camera, name them, say what is not allowed, save.
import { api, h, toast } from "./dom.js";

const screen = () => document.getElementById("screen-setup");
let rules = { zones: [], left_object_s: null, removed_object_s: null };
let measured = {};          // what each sensitivity costs, from scripts/mission_presets.py
let points = [];          // the zone being drawn, as fractions of the picture
let still = null;         // Image of the camera, or null

function draw(canvas) {
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, canvas.width, canvas.height);
  if (still) g.drawImage(still, 0, 0, canvas.width, canvas.height);
  const shape = (list, colour, closed, name) => {
    if (!list.length) return;
    g.beginPath();
    list.forEach(([x, y], i) => g[i ? "lineTo" : "moveTo"](x * canvas.width, y * canvas.height));
    if (closed) g.closePath();
    g.strokeStyle = colour; g.lineWidth = 2; g.stroke();
    g.fillStyle = colour;
    for (const [x, y] of list) g.fillRect(x * canvas.width - 3, y * canvas.height - 3, 6, 6);
    if (name) { g.font = "15px sans-serif"; g.fillText(name, list[0][0] * canvas.width + 6, list[0][1] * canvas.height - 6); }
  };
  for (const zone of rules.zones) shape(zone.polygon, "#7db4ff", true, zone.name);
  shape(points, "#e0a030", false, "");
}

const describe = (z) => [z.entry && "tell me when someone comes in", z.loiter_s && `loitering after ${z.loiter_s} s`,
  z.hours && `allowed ${z.hours.map((p) => p.join(" to ")).join(", ")}`, z.ignore && "people expected here", z.rest && "lying here is expected"]
  .filter(Boolean).join("; ") || "no rule";

async function save(next, done) {
  try {
    rules = await api("/api/camera/rules", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(next) });
    toast(done);
    render();
  } catch (error) {
    toast(error.message);
  }
}

const number = (id) => { const v = document.getElementById(id).value.trim(); return v ? Number(v) : null; };
const field = (id, label, attrs) => h("label", { for: id }, `${label} `, h("input", { id, ...attrs }));

function addZone(event) {
  event.preventDefault();
  if (points.length < 3) return toast("Click at least three corners on the picture first.");
  const from = document.getElementById("z-from").value;
  const to = document.getElementById("z-to").value;
  const zone = { name: document.getElementById("z-name").value, polygon: points,
    entry: document.getElementById("z-entry").checked, loiter_s: number("z-loiter"),
    hours: from && to ? [[from, to]] : null, ignore: document.getElementById("z-ignore").checked,
    rest: document.getElementById("z-rest").checked };
  return save({ ...rules, zones: [...rules.zones, zone] }, "Zone saved.").then(() => { points = []; render(); });
}

const pct = (v) => `${Math.round(v * 100)}%`;
const cost = (name) => Object.entries((measured[name] || {}).measured || {}).filter(([kind]) => kind !== "suspicious" || rules.suspicious === "person").map(([kind, m]) =>
  h("li", {}, `${{ violence: "Violence", fall: "Falls", suspicious: "Suspicious activity" }[kind]}: ${pct(m.caught)} caught, ${pct(m.false_alarms)} false alarms`));

function sensitivity() {
  const now = rules.sensitivity || "balanced";
  return h("div", { class: "stack" }, h("h2", {}, "Sensitivity"),
    h("label", { for: "sense" }, "How readily to alert ",
      h("select", { id: "sense", onchange: (e) => save({ ...rules, sensitivity: e.target.value }, "Saved.") },
        [["quiet", "Quiet: fewer false alarms, misses more"], ["balanced", "Balanced"], ["sensitive", "Sensitive: catches more, more false alarms"]]
          .map(([value, label]) => h("option", { value, selected: value === now }, label)))),
    cost(now).length ? h("ul", { class: "list" }, cost(now)) : null,
    h("p", { class: "note" }, "For comparing the settings only: measured on clips used during development. In new places expect worse, above all for falls (see Performance)."));
}

const SIGNS = [["help", "Calling for help", "a raised hand waving, both hands held up, or arms raised and lowered again and again", 2, 60],
  ["down", "Down and not moving", "lying and hardly moving, also after a fall", 3, 600],
  ["protective", "Protective posture", "both hands held at the face or head", 2, 120],
  ["running", "Sudden running", "several people break into a run at the same time (experimental: missed both runs in our tuning video)", 1, 30]];

function distressSigns() {
  const change = (name, part) => save({ ...rules, signs: { ...rules.signs, [name]: { ...rules.signs[name], ...part } } }, "Saved.");
  return h("div", { class: "stack" }, h("h2", {}, "Distress signs"),
    SIGNS.map(([name, title, what, min, max]) => h("div", {},
      h("label", {}, h("input", { id: `s-${name}`, type: "checkbox", checked: rules.signs[name].on, onchange: (e) => change(name, { on: e.target.checked }) }), ` ${title}: ${what}`), h("br"),
      field(`s-${name}-time`, "For at least (seconds)", { type: "number", min, max, step: 1, value: rules.signs[name].seconds, disabled: !rules.signs[name].on,
        onchange: (e) => (e.target.checkValidity() ? change(name, { seconds: Number(e.target.value) }) : e.target.reportValidity()) }))),
    h("p", { class: "note" }, "One weak sign on its own is only a quiet Watch entry. It becomes an alert when it lasts or when a second sign joins it. Mark beds and sofas as zones where lying is expected."));
}

function render() {
  const canvas = h("canvas", { width: 960, height: still ? Math.round(960 * still.height / still.width) : 540,
    class: "setup-canvas", role: "img", "aria-label": "Camera picture. Click to mark the corners of a new zone." });
  canvas.addEventListener("click", (e) => {
    const box = canvas.getBoundingClientRect();
    points.push([Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)), Math.min(1, Math.max(0, (e.clientY - box.top) / box.height))]);
    draw(canvas);
  });
  const parts = [
    h("h1", {}, "Camera setup"),
    h("p", { class: "note" }, "Click on the picture to mark the corners of an area on the floor. A person is in it when their feet are. Rules have been measured on a few recorded scenes only: check each one on this camera."),
    still ? null : h("p", {}, "No camera picture yet. Start UniGuard with a camera, then press Refresh picture."),
    h("div", { class: "monitor" },
      h("div", { class: "col-video" }, canvas,
        h("p", {}, h("button", { type: "button", onclick: () => { points.pop(); draw(canvas); } }, "Undo corner"), " ",
          h("button", { type: "button", onclick: () => { points = []; draw(canvas); } }, "Start again"), " ",
          h("button", { type: "button", onclick: () => show() }, "Refresh picture"))),
      h("aside", { class: "col-side" },
        h("form", { class: "stack", onsubmit: addZone },
          h("h2", {}, "New zone"),
          field("z-name", "Name", { required: true, maxlength: 40 }),
          h("label", {}, h("input", { id: "z-entry", type: "checkbox" }), " Alert when someone comes in"),
          field("z-loiter", "Alert after staying (seconds)", { type: "number", min: 1 }),
          field("z-from", "Allowed from", { type: "time" }),
          field("z-to", "Allowed until", { type: "time" }),
          h("label", {}, h("input", { id: "z-ignore", type: "checkbox" }), " People are expected here (till, bench)"),
          h("label", {}, h("input", { id: "z-rest", type: "checkbox" }), " Lying here is expected (bed, sofa)"),
          h("button", { type: "submit", class: "primary" }, "Save zone")),
        h("label", {}, h("input", { type: "checkbox", checked: rules.movers, onchange: (e) => save({ ...rules, movers: e.target.checked }, "Saved.") }), " High or distant camera: also count anything that moves as a person"),
        sensitivity(),
        distressSigns(),
        h("div", { class: "stack" }, h("h2", {}, "Suspicious activity (experimental)"),
          h("label", { for: "suspicious" }, "Watch for it ",
            h("select", { id: "suspicious", onchange: (e) => save({ ...rules, suspicious: e.target.value }, "Saved.") },
              [["off", "Off"], ["person", "Each person's behaviour"], ["shop", "Hiding goods in a shop"]]
                .map(([value, label]) => h("option", { value, selected: value === (rules.suspicious || "off") }, label)))),
          h("p", { class: "note" }, "Not proven: in a shop it had never seen, watching each person caught no thefts, and the shop option missed about half. It only adds quiet Watch entries.")),
        h("h2", {}, "Zones"),
        rules.zones.length ? h("ul", { class: "list" }, rules.zones.map((z, i) => h("li", {}, h("strong", {}, z.name), ` ${describe(z)} `,
          h("button", { type: "button", onclick: () => save({ ...rules, zones: rules.zones.filter((_, k) => k !== i) }, "Zone removed.") }, "Remove"))))
          : h("p", { class: "muted" }, "No zones yet, so no zone rule runs."),
        h("form", { class: "stack", onsubmit: (e) => { e.preventDefault(); save({ ...rules, left_object_s: number("o-left"), removed_object_s: number("o-removed") }, "Object rules saved."); } },
          h("h2", {}, "Objects"),
          field("o-left", "Alert when an object is left for (seconds, empty = off)", { type: "number", min: 2, value: rules.left_object_s }),
          field("o-removed", "Alert when something is gone for (seconds, empty = off)", { type: "number", min: 2, value: rules.removed_object_s }),
          h("button", { type: "submit" }, "Save object rules"))))];
  screen().replaceChildren(...parts.filter(Boolean));
  draw(canvas);
}

export async function show() {
  try {
    rules = await api("/api/camera/rules");
    measured = await api("/api/camera/presets");
  } catch (error) {
    screen().replaceChildren(h("h1", {}, "Camera setup"), h("p", {}, error.message));
    return;
  }
  const image = new Image();
  image.onload = () => { still = image; render(); };
  image.onerror = () => { still = null; render(); };
  image.src = `/api/camera/frame.jpg?t=${Date.now()}`;
}
