// The home screen: status band, live picture, current and recent incidents, score timeline.
import { api, chip, clockTime, h, person, svg, toast } from "./dom.js";
import { NOT_WATCHING, action, headline } from "./words.js";

const PICTURE_STATES = new Set(["LIVE", "DELAYED", "STARTING", "FROZEN", "BLACK"]);
const RANK = { Normal: 0, Watch: 1, Potential: 2, Critical: 3 };
const $ = (id) => document.getElementById(id);
let streaming = false;
let seen = null;       // highest incident number and level already announced
let currentId = null;
let drawn = "";        // what the side panel shows, so it is not rebuilt (and focus lost) every half second

export function bandFor(state, level, incident, camera) {
  if (incident && RANK[level] > 0 && (state === "LIVE" || state === "DELAYED")) {
    const late = state === "DELAYED" ? " Decisions are late." : "";
    return [level.toLowerCase(), level.toLowerCase(), `${headline(incident)} on ${camera}`, action(incident) + late];
  }
  if (state === "LIVE" && level === "Normal") {
    return ["ok", "ok", "Nothing detected", `${camera} is being watched. Keep looking: the system can miss events.`];
  }
  const [icon, title, text] = NOT_WATCHING[state] || NOT_WATCHING.CONNECTION;
  return ["off", icon, title, text];
}

function setBand([kind, iconName, title, text]) {
  const band = $("band");
  if ($("band-title").textContent !== title || !band.classList.contains(kind)) {
    band.className = `band ${kind}`;
    band.querySelector("use").setAttribute("href", `#i-${iconName}`);
    $("band-title").textContent = title;
  }
  if ($("band-do").textContent !== text) $("band-do").textContent = text;
}

export function videoUrl() {
  const flag = (id) => ($(id).checked ? "1" : "0");
  return `/video.mjpg?skeleton=${flag("t-skeleton")}&heat=${flag("t-heat")}&blur=${flag("t-blur")}&at=${Date.now()}`;
}

function setPicture(state) {
  const img = $("live");
  const want = PICTURE_STATES.has(state) && !$("screen-monitor").hidden;
  if (want && !streaming) {
    img.src = videoUrl();
    streaming = true;
  } else if (!want && streaming) {
    img.removeAttribute("src");   // never leave the last picture standing as if it were live
    streaming = false;
  }
  img.hidden = !want;
  // with no camera there are no layers to choose and no scores to draw
  for (const el of document.querySelectorAll(".toggles, .timeline")) el.hidden = state === "NO CAMERA";
  $("no-picture").hidden = want;
  $("no-picture").textContent = state === "NO CAMERA" ? "No camera connected" : "No picture";
}

export function restartStream() {
  streaming = false;
}

export async function acknowledge(id = currentId) {
  if (id === null) return;
  try {
    await api(`/api/incidents/${id}/acknowledge`, { method: "POST" });
    drawn = "";
    toast("Acknowledged.");
  } catch (error) {
    toast(error.message);
  }
}

function currentPanel(incident) {
  if (!incident) return h("div", { class: "panel" }, h("p", { class: "muted" }, "No open incident."));
  const done = incident.acknowledged_at;
  return h("div", { class: "panel" },
    chip(incident.level),
    h("h2", {}, headline(incident)),
    h("p", {}, action(incident)),
    h("dl", {},
      h("dt", {}, "Where"), h("dd", {}, incident.camera),
      h("dt", {}, "Since"), h("dd", { class: "num" }, clockTime(incident.started)),
      h("dt", {}, "Who"), h("dd", {}, `${person(incident.person)} (${incident.attribution})`),
      h("dt", {}, "Why"), h("dd", {}, incident.reason)),
    h("div", { class: "actions" },
      h("button", { type: "button", class: "primary", id: "ack", disabled: Boolean(done), onclick: () => acknowledge(incident.id) },
        done ? "Acknowledged" : "Acknowledge (A)"),
      h("a", { class: "button", href: `#incident/${incident.id}` }, "Open details")));
}

export function incidentLine(row) {
  return h("li", {}, h("a", { href: `#incident/${row.id}` },
    chip(row.level), h("span", {}, headline(row)), h("span", { class: "num muted" }, clockTime(row.started))));
}

function drawChart(history, thresholds) {
  const chart = $("chart");
  $("key-suspicious").hidden = thresholds.suspicious === undefined;
  const x = (ago) => 600 * (1 - ago / 300);
  const y = (score) => 116 - 112 * score;
  const parts = [];
  for (const [name, key] of [["violence", "violence_potential"], ["fall", "fall"], ["suspicious", "suspicious"]]) {
    const t = thresholds[key];
    if (t === undefined) continue;     // this module is off for the camera
    parts.push(svg("path", { class: `threshold ${name}`, d: `M0 ${y(t)}H600` }));
    let d = "";
    let previous = null;
    for (const point of history) {
      // a gap in the points (camera offline) leaves a gap in the line, not a straight stroke across it
      d += `${previous !== null && previous - point.ago < 8 ? "L" : "M"}${x(point.ago).toFixed(1)} ${y(point[name] || 0).toFixed(1)}`;
      previous = point.ago;
    }
    if (d) parts.push(svg("path", { class: name, d }));
  }
  chart.replaceChildren(...parts);
}

function announce(recent, sound) {
  const open = recent.filter((r) => r.status === "open" && r.level !== "Watch");
  const key = open.map((r) => `${r.id}:${RANK[r.level]}`);
  if (seen !== null && key.some((k) => !seen.has(k))) {
    const band = $("band");
    band.classList.remove("new");
    void band.offsetWidth;        // restart the animation
    band.classList.add("new");
    sound();
  }
  seen = new Set([...(seen || []), ...key]);
}

export async function playScene(scene, reset = false) {
  if (!$("demo").childElementCount || scene >= $("demo").childElementCount - 1) return;   // the last button is Reset
  try {
    await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene, reset }) });
    drawn = "";
    if (reset) toast("Demo reset.");
  } catch (error) {
    toast(error.message);
  }
}

function drawScenes(names, playing) {
  const bar = $("demo");
  bar.hidden = !names;
  if (!names) return;
  if (bar.childElementCount !== names.length + 1) {
    bar.replaceChildren(...names.map((name, i) => h("button", { type: "button", title: `Play this scene (${i + 1})`,
      onclick: () => playScene(i) }, `${i + 1} ${name}`)),
    h("button", { type: "button", title: "First scene, empty incident list (R)", onclick: () => playScene(0, true) }, "Reset (R)"));
  }
  names.forEach((_, i) => bar.children[i].setAttribute("aria-pressed", String(i === playing)));
}

export function update(message, sound) {
  const { status, current, recent, history, thresholds } = message;
  currentId = current ? current.id : null;
  setBand(bandFor(status.state, status.level, current, status.camera));
  setPicture(status.state);
  $("scene").hidden = !status.scene;          // demo mode says which recorded scene is playing
  $("scene").textContent = status.scene ? `${status.scene}. Video: ${status.scene_credit || "own"}` : "";
  drawScenes(status.scenes, status.scene_index);
  const hidden = status.unknown_people || [];   // never let "nothing detected" stand for people nobody can judge
  $("unknown").hidden = !hidden.length;
  $("unknown").textContent = `Distress unknown for ${hidden.length === 1 ? "one person" : `${hidden.length} people`}: their body is hidden or too small.`;
  announce(recent, sound);
  const key = JSON.stringify([current && [current.id, current.level, current.category, current.reason, current.person,
    current.acknowledged_at], recent.map((r) => [r.id, r.level, r.category])]);
  if (key !== drawn) {
    drawn = key;
    const focused = document.activeElement && document.activeElement.id;
    $("current").replaceChildren(currentPanel(current));
    $("recent").replaceChildren(...(recent.length ? recent.map(incidentLine)
      : [h("li", {}, h("p", { class: "muted" }, "No incidents yet."))]));
    if (focused === "ack") $("ack")?.focus();
  }
  drawChart(history, thresholds);
}

export function disconnected() {
  setBand(bandFor("CONNECTION", null, null, ""));
  setPicture("CONNECTION");
  currentId = null;
  drawn = "";
  $("current").replaceChildren(h("div", { class: "panel" }, h("p", { class: "muted" }, "No current information.")));
}

export function start() {
  for (const id of ["t-skeleton", "t-heat", "t-blur"]) {
    const box = $(id);
    box.checked = localStorage.getItem(id) === "1";
    box.addEventListener("change", () => {
      localStorage.setItem(id, box.checked ? "1" : "0");
      if (streaming) $("live").src = videoUrl();
    });
  }
  $("live").addEventListener("error", restartStream);   // the next status message asks for the picture again
}
