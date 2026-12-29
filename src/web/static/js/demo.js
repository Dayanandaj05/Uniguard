// The demo screen: a large picture, five tests to switch between, and videos from this computer.
import { api, h, icon, toast } from "./dom.js";

const $ = (id) => document.getElementById(id);
const FIRST_DECISION_S = 5;      // one decision needs this much video
const KIND = {                   // test name -> which incidents belong to it, and its live score
  Violence: { is: (r) => r.module === "Violence", score: "violence", limit: "violence_potential", word: "Violence" },
  Fall: { is: (r) => r.module === "Distress" && r.category === "fall", score: "fall", limit: "fall", word: "Fall" },
  "Calling for help": { is: (r) => r.category === "Calling for help", word: "Calling for help" },
  "Zone entry": { is: (r) => r.module === "Zone entry", word: "Zone entry" },
};
const OTHER = { "lying down": "Lying down", "Person down, not moving": "Person down", "Protective posture": "Hands over face", "hands covering face": "Hands over face" };
const NAMES = Object.keys(KIND);
let status = null;
let wanted = null;               // the test just chosen: shown at once, before the server confirms it
let wantedAt = 0;
let announced = new Set();
let streaming = false;
let drawing = null;
let sideKey = "";
let limits = {};

const nameOf = (row) => NAMES.find((n) => KIND[n].is(row));
const wordFor = (row) => (nameOf(row) ? KIND[nameOf(row)].word : OTHER[row.category] || row.category);
const active = () => (wanted === null ? status?.scene_index : wanted);

export const isDemo = () => Boolean(status?.stay);

export async function play(index) {
  if (!isDemo() || index < 0 || index >= status.scenes.length + status.added.length) return;
  wanted = index;
  wantedAt = performance.now();
  stopDrawing();
  if (document.activeElement?.closest(".d-side")) document.activeElement.blur();
  render();
  try {
    await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scene: index }) });
  } catch (error) {
    wanted = null;
    toast(error.message);
  }
}

export function replay() {
  if (active() !== undefined && active() !== null) play(active());
}

export function choose() {
  if (isDemo()) $("d-file").click();
}

async function upload(files) {
  const list = [...files];
  if (!list.length || !isDemo()) return;
  $("d-upload").disabled = true;
  $("d-upload").lastChild.textContent = "Loading";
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
  $("d-file").value = "";
  $("d-upload").disabled = false;
  $("d-upload").lastChild.textContent = "Upload video";
}

/* ---- picture ---- */
function stream() {
  const flag = (id) => ($(id).getAttribute("aria-pressed") === "true" ? 1 : 0);
  $("d-live").src = `/video.mjpg?fps=30&skeleton=${flag("d-skeleton")}&heat=${flag("d-heat")}&at=${Date.now()}`;
  streaming = true;
}

export function show() {
  if (isDemo() && !streaming) stream();
}

export function hide() {
  $("d-live").removeAttribute("src");
  streaming = false;
}

/* ---- zone ---- */
function pointer(event) {
  // the picture is letterboxed inside its frame: work in fractions of the picture itself
  const img = $("d-live");
  const box = img.getBoundingClientRect();
  const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
  const w = img.naturalWidth * scale;
  const hgt = img.naturalHeight * scale;
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return [clamp((event.clientX - box.left - (box.width - w) / 2) / w), clamp((event.clientY - box.top - (box.height - hgt) / 2) / hgt),
    box, w, hgt];
}

function stopDrawing() {
  drawing = null;
  $("d-zone").setAttribute("aria-pressed", "false");
  $("d-stage").classList.remove("drawing");
  $("d-box").hidden = true;
}

function startDrawing() {
  if (status?.zone_drawn) { setZone(null); return; }
  if (drawing) { stopDrawing(); return; }
  drawing = {};
  $("d-zone").setAttribute("aria-pressed", "true");
  $("d-stage").classList.add("drawing");
  toast("Drag a box on the video.");
}

function dragBox(event) {
  if (!drawing?.from) return;
  const [x, y, box, w, hgt] = pointer(event);
  drawing.to = [x, y];
  const [x0, y0] = drawing.from;
  const el = $("d-box");
  el.hidden = false;
  el.style.left = `${(box.width - w) / 2 + Math.min(x, x0) * w}px`;
  el.style.top = `${(box.height - hgt) / 2 + Math.min(y, y0) * hgt}px`;
  el.style.width = `${Math.abs(x - x0) * w}px`;
  el.style.height = `${Math.abs(y - y0) * hgt}px`;
}

async function setZone(polygon) {
  try {
    await api("/api/demo/zone", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ polygon }) });
    toast(polygon ? "Zone set." : "Zone cleared.");
  } catch (error) {
    toast(error.message);
  }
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

/* ---- what is shown ---- */
function verdict(found) {
  if (!found.length) {
    if (wanted !== null) return ["wait", "Analysing", 0];
    if (["LIVE", "DELAYED"].includes(status.state)) return ["ok", "Nothing detected", null];
    if (status.state === "STARTING") return ["wait", "Analysing", Math.min(1, (status.scene_s || 0) / FIRST_DECISION_S)];
    return ["wait", { FROZEN: "Picture is not moving", BLACK: "Picture is black" }[status.state] || "No picture", null];
  }
  const critical = found.some((r) => r.level === "Critical");
  const names = [...new Set(found.map(wordFor))];
  return [critical ? "critical" : "potential", names.join(" + "), null];
}

function render(history = null, thresholds = null) {
  if (thresholds) limits = thresholds;
  const found = wanted === null ? status.detected : [];
  const [kind, title, progress] = verdict(found);
  const stage = $("d-stage");
  stage.dataset.kind = kind;
  if ($("d-title").textContent !== title) $("d-title").textContent = title;
  $("d-title").previousElementSibling.querySelector("use").setAttribute("href", `#i-${{ ok: "ok", wait: "wait" }[kind] || kind}`);
  $("d-progress").hidden = progress === null;
  $("d-progress").style.setProperty("--done", progress ?? 0);
  const item = status.added.find((a) => a.index === active());
  $("d-source").textContent = item ? item.name : (wanted === null ? status.scene_credit || "" : "");

  $("d-zone").textContent = status.zone_drawn ? "Clear zone" : "Draw zone";

  const buttons = $("d-tests");
  if (buttons.childElementCount !== status.scenes.length) {
    buttons.replaceChildren(...status.scenes.map((name, i) => h("button", { type: "button", class: "test", title: `Key ${i + 1}`, onclick: () => play(i) },
      h("span", { class: "key" }, String(i + 1)), h("span", { class: "name" }, name), h("span", { class: "result" }),
      KIND[name]?.score ? h("span", { class: "bar" }, h("i", {}), h("b", {})) : null)));
  }
  const last = history && history.length && status.state !== "STARTING" && wanted === null ? history[history.length - 1] : null;
  status.scenes.forEach((name, i) => {
    const el = buttons.children[i];
    el.setAttribute("aria-pressed", String(i === active()));
    const hit = KIND[name] && found.find(KIND[name].is);
    el.dataset.level = hit ? hit.level.toLowerCase() : "";
    const result = el.querySelector(".result");
    const text = hit ? (hit.after_s ? `${Math.round(hit.after_s)} s` : "Yes") : "";
    if (result.dataset.text !== text) {
      result.dataset.text = text;
      result.replaceChildren(...(text ? [icon(hit.level.toLowerCase()), text] : []));
    }
    const bar = el.querySelector(".bar");
    if (bar && (history || wanted !== null)) {
      bar.style.setProperty("--score", last ? last[KIND[name].score] : 0);
      if (thresholds) bar.style.setProperty("--limit", thresholds[KIND[name].limit]);
    }
  });

  const key = JSON.stringify([status.added, active(), found.map((r) => [r.id, r.level, r.evidence, r.reason])]);
  if (key === sideKey) return;
  sideKey = key;
  $("d-added").replaceChildren(...status.added.map((a) => h("button", { type: "button", class: "added", "aria-pressed": String(a.index === active()),
    onclick: () => play(a.index) }, a.name)));
  const main = found.find((r) => r.level === "Critical") || found[0];
  $("d-why").hidden = !main;
  if (main) {
    const shots = ["person", "heatmap", "key_frame"].filter((n) => main.evidence[n]).slice(0, 2);
    $("d-why").replaceChildren(
      h("p", {}, main.peak_score && main.threshold
        ? `Score ${main.peak_score.toFixed(2)}, alert from ${(limits[KIND[nameOf(main)]?.limit] ?? main.threshold).toFixed(2)}` : main.reason),
      h("div", { class: "shots" }, shots.map((n) => h("img", { src: `/api/incidents/${main.id}/file/${n}`, alt: n.replace("_", " ") }))),
      h("a", { class: "button", href: `#incident/${main.id}` }, "Details"));
  }
}

export function update(message, sound) {
  status = message.status;
  const demo = isDemo();
  document.body.classList.toggle("demo-mode", demo);
  if (!demo) return;
  // the choice is confirmed when that scene is on and has begun again
  const settled = performance.now() - wantedAt > 700;
  if (wanted !== null && status.scene_index === wanted && settled && (status.scene_s ?? 99) < 4) wanted = null;
  else if (wanted !== null && performance.now() - wantedAt > 5000) wanted = null;
  if (wanted === null) {
    const fresh = status.detected.filter((r) => !announced.has(`${r.id}${r.level}`));
    if (fresh.length) {
      fresh.forEach((r) => announced.add(`${r.id}${r.level}`));
      const banner = $("d-banner");
      banner.classList.remove("new");
      void banner.offsetWidth;
      banner.classList.add("new");
      sound();
    }
  }
  if (!$("screen-demo").hidden) show();
  render(message.history, message.thresholds);
}

export function disconnected() {
  if (!isDemo()) return;
  hide();
  $("d-stage").dataset.kind = "wait";
  $("d-title").textContent = "Not connected";
  $("d-progress").hidden = true;
}

export function start() {
  for (const id of ["d-skeleton", "d-heat"]) {
    const on = localStorage.getItem(id);
    $(id).setAttribute("aria-pressed", String(on === null ? id === "d-skeleton" : on === "1"));
    $(id).addEventListener("click", () => {
      const now = $(id).getAttribute("aria-pressed") !== "true";
      $(id).setAttribute("aria-pressed", String(now));
      localStorage.setItem(id, now ? "1" : "0");
      stream();
    });
  }
  $("d-live").addEventListener("error", () => { streaming = false; });
  $("d-replay").addEventListener("click", replay);
  $("d-upload").addEventListener("click", choose);
  $("d-file").addEventListener("change", (e) => upload(e.target.files));
  $("d-zone").addEventListener("click", startDrawing);
  const stage = $("d-stage");
  stage.addEventListener("pointerdown", (e) => {
    if (!drawing || e.target.closest("button")) return;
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
    location.hash = "#demo";
    upload(e.dataTransfer.files);
  });
}
