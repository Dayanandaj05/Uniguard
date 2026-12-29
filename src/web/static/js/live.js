// The Live screen: the picture, a one-minute timeline, and one panel that says what is happening.
// The same screen serves a real camera and the demo, where recorded videos are chosen from a menu.
import { api, clockTime, h, svg, toast } from "./dom.js";
import { NOT_WATCHING, action, headline, shortName, subject, why } from "./words.js";

const $ = (id) => document.getElementById(id);
const RANK = { Normal: 0, Watch: 1, Potential: 2, Critical: 3 };
const PICTURE_STATES = new Set(["LIVE", "DELAYED", "STARTING", "FROZEN", "BLACK"]);
const BROKEN = new Set(["OFFLINE", "FROZEN", "BLACK", "CONNECTION"]);
const FIRST_DECISION_S = 2;          // the first look needs this much video
const HELP_FULL = 1.25;              // the help line is the share of the needed time, so the limit is at 1
const LAYERS = { "t-boxes": "boxes", "t-skeleton": "skeleton", "t-heat": "heat", "t-zones": "zones", "t-blur": "blur" };
const ROWS = [["violence", "Violence", "violence_potential"], ["fall", "Fall", "fall"],
  ["suspicious", "Suspicious", "suspicious"], ["help", "Help", null]];

let status = null;
let last = null;                     // the newest message from the server
let wanted = null;                   // the video just chosen: shown at once, before the server confirms it
let wantedAt = 0;
let streaming = false;
let paused = false;
let drawing = null;
let shown = "";                      // what the side panel holds, so it is not rebuilt (and focus lost) twice a second
let menu = "";
let announced = null;
let main = null;                     // the incident the panel is about
let sceneShown = null;               // demo: which video the timeline belongs to, and since when
let sceneAt = 0;

export const isDemo = () => Boolean(status?.stay);          // one clip repeats until another is chosen
export const hasClips = () => Boolean(status?.scenes?.length);  // recorded clips, chosen from the menu
const active = () => (wanted === null ? status?.scene_index : wanted);
const count = () => (hasClips() ? status.scenes.length + (status.added?.length || 0) : 0);

/* ---- choosing a video (demo) ---- */
export async function play(index) {
  if (index < 0 || index >= count()) return;
  wanted = index;
  wantedAt = performance.now();
  stopDrawing();
  setPaused(false);
  render();
  try {
    await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene: index }) });
  } catch (error) {
    wanted = null;
    toast(error.message);
  }
}

export function playKey(number) {
  if (hasClips() && number <= status.scenes.length) play(number - 1);
}

// R: this clip again; in a playlist that moves on by itself, the first clip with an empty list
export async function replay() {
  if (!hasClips()) return;
  if (isDemo()) { play(active()); return; }
  try {
    await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene: 0, reset: true }) });
    toast("Demo reset.");
  } catch (error) {
    toast(error.message);
  }
}

export function choose() {
  if (isDemo()) $("file").click();
}

async function upload(files) {
  const list = [...files];
  if (!list.length || !isDemo()) return;
  $("upload").disabled = true;
  $("upload").textContent = "Loading";
  for (const file of list) {
    const form = new FormData();
    form.append("file", file);
    try {
      const { scene } = await api("/api/demo/videos", { method: "POST", body: form });
      wanted = scene;
      wantedAt = performance.now();
    } catch (error) {
      toast(`${file.name}: ${error.message}`);
    }
  }
  $("file").value = "";
  $("upload").disabled = false;
  $("upload").textContent = "Upload video";
}

function drawMenu() {
  if (!hasClips()) return;
  const names = [...status.scenes, ...(status.added || []).map((a) => a.name)];
  const key = JSON.stringify(names);
  if (key !== menu) {
    menu = key;
    $("clip").replaceChildren(...names.map((name, i) =>
      h("option", { value: i }, i < status.scenes.length ? `${i + 1}  ${name}` : name)));
  }
  const now = active();
  if (now !== undefined && now !== null && document.activeElement !== $("clip")) $("clip").value = String(now);
}

/* ---- picture ---- */
const on = (id) => $(id).getAttribute("aria-pressed") === "true";

function stream() {
  const flags = Object.entries(LAYERS).map(([id, name]) => `${name}=${on(id) ? 1 : 0}`).join("&");
  $("live").src = `/video.mjpg?fps=${isDemo() ? 30 : 12}&${flags}&at=${Date.now()}`;
  streaming = true;
}

function setPicture(state) {
  const want = PICTURE_STATES.has(state) && !$("screen-live").hidden && !paused;
  if (want && !streaming) stream();
  else if (!want && streaming && !paused) {
    $("live").removeAttribute("src");   // never leave the last picture standing as if it were live
    streaming = false;
  }
  if (BROKEN.has(state) && state !== "FROZEN" && state !== "BLACK") setPaused(false);
  $("live").hidden = !want;
  $("stage").dataset.picture = want || paused ? "yes" : "no";
}

function setPaused(value) {
  if (value === paused) return;
  const img = $("live");
  const still = $("still");
  if (value) {
    if (!img.naturalWidth) return;
    still.width = img.naturalWidth;
    still.height = img.naturalHeight;
    still.getContext("2d").drawImage(img, 0, 0);
    img.removeAttribute("src");
    streaming = false;
  }
  paused = value;
  still.hidden = !value;
  $("paused").hidden = !value;
  img.hidden = value;
  $("pause").setAttribute("aria-pressed", String(value));
  $("pause").textContent = value ? "Resume" : "Pause";
  if (!value && status) setPicture(status.state);
}

export function restartStream() {
  streaming = false;
}

export function hide() {
  $("live").removeAttribute("src");
  streaming = false;
}

export function show() {
  if (status) setPicture(status.state);
}

/* ---- zone (demo) ---- */
function pointer(event) {
  // the picture is letterboxed inside its frame: work in fractions of the picture itself
  const img = paused ? $("still") : $("live");
  const box = $("stage").getBoundingClientRect();
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  const scale = Math.min(box.width / width, box.height / height);
  const w = width * scale;
  const hgt = height * scale;
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return [clamp((event.clientX - box.left - (box.width - w) / 2) / w), clamp((event.clientY - box.top - (box.height - hgt) / 2) / hgt),
    box, w, hgt];
}

function stopDrawing() {
  drawing = null;
  $("draw").setAttribute("aria-pressed", "false");
  $("stage").classList.remove("drawing");
  $("box").hidden = true;
}

async function setZone(polygon) {
  try {
    await api("/api/demo/zone", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ polygon }) });
    toast(polygon ? "Zone set." : "Zone cleared.");
  } catch (error) {
    toast(error.message);
  }
}

function startDrawing() {
  if (status?.zone_drawn) { setZone(null); return; }
  if (drawing) { stopDrawing(); return; }
  drawing = {};
  $("draw").setAttribute("aria-pressed", "true");
  $("stage").classList.add("drawing");
  toast("Drag a box on the video.");
}

function dragBox(event) {
  if (!drawing?.from) return;
  const [x, y, box, w, hgt] = pointer(event);
  drawing.to = [x, y];
  const [x0, y0] = drawing.from;
  const el = $("box");
  el.hidden = false;
  el.style.left = `${(box.width - w) / 2 + Math.min(x, x0) * w}px`;
  el.style.top = `${(box.height - hgt) / 2 + Math.min(y, y0) * hgt}px`;
  el.style.width = `${Math.abs(x - x0) * w}px`;
  el.style.height = `${Math.abs(y - y0) * hgt}px`;
}

function endBox() {
  if (!drawing?.from) return;
  const [x0, y0] = drawing.from;
  const [x1, y1] = drawing.to || drawing.from;
  const small = Math.abs(x1 - x0) < 0.02 || Math.abs(y1 - y0) < 0.02;
  stopDrawing();
  if (small) return;
  const [l, r, t, b] = [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)];
  setZone([[l, t], [r, t], [r, b], [l, b]]);
}

/* ---- what is happening ---- */
function alerts() {
  if (wanted !== null || !status) return [];
  if (isDemo()) return status.detected;               // all this video has raised: an alert does not come and go
  const current = last?.current;
  return current && RANK[status.level] >= 2 ? [current] : [];
}

function seconds(row) {
  const said = /for (\d+) seconds/.exec(row.reason || "");   // a sign's own time: the panel and the reason must agree
  if (said) return Number(said[1]);
  if (!row.started || !row.ended) return 0;
  return Math.round((new Date(row.ended) - new Date(row.started)) / 1000);
}

function panel(found) {
  const state = status.state;
  if (BROKEN.has(state)) {
    const [, title] = NOT_WATCHING[state];
    return ["critical", title, state === "OFFLINE" || state === "CONNECTION" ? "Trying to reconnect" : "Nothing is being watched"];
  }
  if (wanted !== null) return ["plain", "Starting", "First answer in a few seconds"];
  if (found.length) {
    const top = found.find((r) => r.level === "Critical") || found[0];
    const names = [...new Set(found.map(shortName))];
    const length = seconds(top);
    const sub = [subject(top), length >= 1 ? `for ${length} seconds` : ""].filter(Boolean).join(", ");
    return [top.level === "Critical" ? "critical" : "potential", names.join(" + "),
      state === "DELAYED" ? `${sub}. Decisions are late.` : sub];
  }
  if (state === "LIVE") {
    const n = status.people ?? 0;
    // "nobody" would claim too much: small or hidden people are sometimes not found
    const view = n === 0 ? "No person detected" : `${n === 1 ? "1 person" : `${n} people`} in view`;
    return ["ok", "No alerts", view];
  }
  if (state === "STARTING") return ["plain", "Starting", "First answer in a few seconds"];
  const [, title, text] = NOT_WATCHING[state] || NOT_WATCHING.CONNECTION;
  return ["plain", title, text];
}

function explain(found) {
  const state = status.state;
  if (BROKEN.has(state)) {
    const age = status.frame_age_s;
    return [h("p", {}, NOT_WATCHING[state][2]),
      state === "OFFLINE" && age !== null && age !== undefined ? h("p", { class: "muted" }, `Last frame received ${Math.round(age)} seconds ago.`) : null];
  }
  if (!found.length) {
    if (state !== "LIVE" || wanted !== null) return [];
    const hidden = status.unknown_people || [];   // never let "No alerts" stand for people nobody can judge
    const current = last?.current;
    return [
      status.level === "Watch" && current ? h("p", {}, h("a", { href: `#incident/${current.id}` }, `Keeping an eye: ${headline(current).toLowerCase()}.`)) : null,
      hidden.length ? h("p", {}, `Cannot judge distress for ${hidden.length === 1 ? "one person" : `${hidden.length} people`}: body hidden or too small.`) : null,
      h("p", { class: "muted" }, "It can miss events. Keep looking.")];
  }
  const named = main.module === "Violence" && main.evidence.person2;   // two people moved the score: show both
  const pictures = (named ? [["person", `Person ${main.who.named[0]}`], ["person2", `Person ${main.who.named[1]}`]]
    : [["key_frame", "Key moment"], ["person", "Person"], ["heatmap", "Where the model looked"]])
    .filter(([name]) => main.evidence[name]).slice(0, 2);
  return [
    h("h2", {}, "Why it was flagged"),
    pictures.length ? h("div", { class: `shots n${pictures.length}` }, pictures.map(([name, caption]) =>
      h("figure", {}, h("img", { src: `/api/incidents/${main.id}/file/${name}`, alt: caption }), h("figcaption", {}, caption))))
      : h("div", { class: "shots n1" }, h("figure", {}, h("img", { src: `/api/camera/frame.jpg?alert=${main.id}`, alt: "Camera picture" }),
        h("figcaption", {}, "Camera picture. The clip is being saved."))),
    h("p", {}, why(main)),
    h("p", {}, action(main)),
    h("p", {}, h("a", { href: `#incident/${main.id}` }, "Open incident"))];
}

async function send(path, body, done) {
  try {
    await api(`/api/incidents/${main.id}/${path}`, body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
      : { method: "POST" });
    toast(done);
  } catch (error) {
    toast(error.message);
  }
}

export function acknowledge() {
  if (main && !main.acknowledged_at) send("acknowledge", null, "Acknowledged.");
}

async function verdict(value) {
  const incident = main;
  await send("review", { verdict: value }, value === "confirmed" ? "Saved as confirmed." : "Saved as a false alarm.");
  if (incident && !incident.acknowledged_at) await api(`/api/incidents/${incident.id}/acknowledge`, { method: "POST" }).catch(() => {});
}

function decide(found) {
  if (!found.length) return [];
  return [
    h("button", { type: "button", class: "primary", id: "confirm", "aria-pressed": String(main.review === "confirmed"),
      onclick: () => verdict("confirmed") }, main.review === "confirmed" ? "Confirmed" : "Confirm"),
    h("button", { type: "button", id: "false", "aria-pressed": String(main.review === "false alarm"),
      onclick: () => verdict("false alarm") }, main.review === "false alarm" ? "Marked false" : "False alarm")];
}

function earlier(rows) {
  if (!rows.length) return [h("h2", {}, "Earlier today"), h("p", { class: "muted" }, "No incidents yet.")];
  return [h("h2", {}, "Earlier today"), h("ul", {}, rows.slice(0, 4).map((r) => h("li", {}, h("a", { href: `#incident/${r.id}` },
    r.evidence.key_frame ? h("img", { src: `/api/incidents/${r.id}/file/key_frame`, alt: "" }) : h("span", { class: "thumb" }),
    h("span", {}, headline(r)), h("span", { class: "num muted" }, clockTime(r.started).slice(0, 5))))))];
}

function renderSide() {
  const found = alerts();
  main = found.find((r) => r.level === "Critical") || found[0] || null;
  const [kind, title, sub] = panel(found);
  const state = $("state");
  state.dataset.kind = kind;
  if ($("state-title").textContent !== title) $("state-title").textContent = title;
  if ($("state-sub").textContent !== sub) $("state-sub").textContent = sub;
  const starting = status.state === "STARTING" && wanted === null && !found.length;
  $("progress").hidden = !starting;
  $("progress").style.setProperty("--done", Math.min(1, (status.scene_s || 0) / FIRST_DECISION_S));

  const recent = last?.recent || [];
  const key = JSON.stringify([kind, status.state, status.level, wanted, status.unknown_people, Math.round(status.frame_age_s || 0),
    found.map((r) => [r.id, r.level, r.reason, r.review, r.acknowledged_at, r.peak_score, Object.keys(r.evidence), r.who?.named]),
    recent.map((r) => [r.id, r.level, Object.keys(r.evidence)])]);
  if (key === shown) return;
  shown = key;
  const focused = document.activeElement?.id;
  $("why").replaceChildren(...explain(found).filter(Boolean));
  $("actions").hidden = !found.length;
  $("actions").replaceChildren(...decide(found));
  const quiet = !found.length && !BROKEN.has(status.state);
  $("earlier").hidden = !quiet;
  $("earlier").replaceChildren(...(quiet ? earlier(recent) : []));
  if (focused === "confirm" || focused === "false") $(focused)?.focus();
}

/* ---- timeline ---- */
function drawTimeline(history, thresholds, state) {
  const parts = [];
  const x = (ago) => 1000 * (1 - ago / 60);
  const y = (v) => 38 - 34 * v;
  const newest = history.length ? history[history.length - 1] : null;
  for (const [key, label, limit] of ROWS) {
    const threshold = limit === null ? 1 / HELP_FULL : thresholds[limit];
    if (threshold === undefined) continue;      // this module is off for the camera
    const value = (p) => (key === "help" ? (p.help || 0) / HELP_FULL : p[key] || 0);
    let d = "";
    let previous = null;
    for (const point of history) {
      if (point[key] === null) continue;        // not judged in this short first window
      // a gap in the points (camera offline) leaves a gap in the line, not a straight stroke across it
      d += `${previous !== null && previous - point.ago < 8 ? "L" : "M"}${x(point.ago).toFixed(1)} ${y(value(point)).toFixed(1)}`;
      previous = point.ago;
    }
    if (newest && state === "LIVE" && newest.ago < 5) d += `L1000 ${y(value(newest)).toFixed(1)}`;
    const over = Boolean(newest && state === "LIVE" && value(newest) >= threshold);
    const chart = svg("svg", { viewBox: "0 0 1000 40", preserveAspectRatio: "none", "data-row": key });
    const clip = svg("clipPath", { id: `above-${key}` });
    clip.append(svg("rect", { x: -100, y: -10, width: 1200, height: y(threshold) + 10 }));
    chart.append(clip, svg("path", { class: "limit", d: `M0 ${y(threshold)}H1000` }));
    if (d) chart.append(svg("path", { class: "line", d }), svg("path", { class: "above", d, "clip-path": `url(#above-${key})` }));
    if (newest && BROKEN.has(state)) chart.append(svg("path", { class: "gap", d: `M${x(Math.min(newest.ago, 60))} 2V38` }));
    parts.push(h("div", { class: `row${over ? " over" : ""}` }, h("span", {}, label), chart));
  }
  $("rows").replaceChildren(...parts);
}

function render() {
  if (!status) return;
  drawMenu();
  renderSide();
  $("source").textContent = !isDemo() ? (status.scene ? `${status.scene}. Video: ${status.scene_credit || "own"}` : "")
    : wanted !== null ? "" : (status.added || []).find((a) => a.index === active())?.name || status.scene_credit || "";
  $("draw").textContent = status.zone_drawn ? "Clear zone" : "Draw zone";
}

function announce(rows, sound) {
  const keys = rows.map((r) => `${r.id}:${r.level}`);
  if (announced !== null && keys.some((k) => !announced.has(k))) sound();
  announced = new Set([...(announced || []), ...keys]);
}

export function update(message, sound) {
  last = message;
  status = message.status;
  document.body.classList.toggle("demo-mode", hasClips());
  document.body.classList.toggle("stay", isDemo());
  if (isDemo()) {
    // the choice is confirmed when that video is on and has begun again
    const settled = performance.now() - wantedAt > 700;
    if (wanted !== null && status.scene_index === wanted && settled && (status.scene_s ?? 99) < 4) wanted = null;
    else if (wanted !== null && performance.now() - wantedAt > 5000) wanted = null;
  }
  if (isDemo() && status.scene_index !== sceneShown) {
    sceneShown = status.scene_index;
    sceneAt = performance.now();
  }
  const age = isDemo() ? (performance.now() - sceneAt) / 1000 : 60;
  announce(isDemo() ? alerts() : message.recent.filter((r) => r.status === "open" && RANK[r.level] >= 2), sound);
  setPicture(status.state);
  render();
  drawTimeline(wanted === null ? message.history.filter((p) => p.ago <= Math.min(age, 61)) : [], message.thresholds, status.state);
}

export function disconnected() {
  if (!status) status = { state: "CONNECTION", scenes: [], added: [], detected: [] };
  status = { ...status, state: "CONNECTION" };
  last = null;
  wanted = null;
  setPaused(false);
  setPicture("CONNECTION");
  renderSide();
  drawTimeline([], {}, "CONNECTION");
}

export function start() {
  for (const id of Object.keys(LAYERS)) {
    const saved = localStorage.getItem(id);
    if (saved !== null) $(id).setAttribute("aria-pressed", String(saved === "1"));
    $(id).addEventListener("click", () => {
      const now = !on(id);
      $(id).setAttribute("aria-pressed", String(now));
      localStorage.setItem(id, now ? "1" : "0");
      setPaused(false);
      if (streaming) stream();
    });
  }
  $("pause").addEventListener("click", () => setPaused(!paused));
  $("live").addEventListener("error", restartStream);   // the next status message asks for the picture again
  $("clip").addEventListener("change", (e) => { e.target.blur(); play(Number(e.target.value)); });
  $("upload").addEventListener("click", choose);
  $("file").addEventListener("change", (e) => upload(e.target.files));
  $("draw").addEventListener("click", startDrawing);
  const stage = $("stage");
  stage.addEventListener("pointerdown", (e) => {
    if (!drawing) return;
    e.preventDefault();
    stage.setPointerCapture(e.pointerId);
    drawing.from = pointer(e).slice(0, 2);
  });
  stage.addEventListener("pointermove", dragBox);
  stage.addEventListener("pointerup", endBox);
  // a video may be dropped anywhere on the page
  window.addEventListener("dragover", (e) => { if (isDemo()) { e.preventDefault(); document.body.classList.add("dropping"); } });
  window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) document.body.classList.remove("dropping"); });
  window.addEventListener("drop", (e) => {
    if (!isDemo()) return;
    e.preventDefault();
    document.body.classList.remove("dropping");
    location.hash = "#live";
    upload(e.dataTransfer.files);
  });
}
