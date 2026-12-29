// Screen switching, the status connection, keyboard shortcuts, sound and theme.
import { toast } from "./dom.js";
import * as demo from "./demo.js";
import * as incidents from "./incidents.js";
import * as monitor from "./monitor.js";
import * as pages from "./pages.js";
import * as review from "./review.js";
import * as setup from "./setup.js";

const $ = (id) => document.getElementById(id);
const STALE_MS = 3000;
let muted = localStorage.getItem("sound") !== "1";
let lastMessage = 0;
let listKey = "";
let audio = null;

const home = () => (demo.isDemo() ? "demo" : "monitor");

function route() {
  if (demo.isDemo() && ["", "#monitor"].includes(location.hash)) { location.replace("#demo"); return; }
  const [name, id] = (location.hash.slice(1) || home()).split("/");
  const screen = { demo: "demo", monitor: "monitor", incidents: "incidents", incident: "incidents", review: "review",
    performance: "performance", setup: "setup", system: "system" }[name] || "monitor";
  for (const el of document.querySelectorAll(".screen")) el.hidden = el.id !== `screen-${screen}`;
  for (const a of document.querySelectorAll("nav a")) {
    if (a.dataset.screen === screen) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  review.stop();
  monitor.restartStream();
  if (screen !== "monitor") $("live").removeAttribute("src");
  if (screen === "demo") demo.show(); else demo.hide();
  if (name === "incident") incidents.showOne(Number(id));
  else if (screen === "incidents") incidents.showList();
  if (screen === "review") review.show();
  if (screen === "performance") pages.performance();
  if (screen === "system") pages.system();
  if (screen === "setup") setup.show();
}

function beep() {
  if (muted) return;
  try {
    audio = audio || new AudioContext();
    for (const at of [0, 0.28, 0.56]) {
      const osc = audio.createOscillator();
      const gain = audio.createGain();
      osc.frequency.value = 880;
      gain.gain.value = 0.12;
      osc.connect(gain).connect(audio.destination);
      osc.start(audio.currentTime + at);
      osc.stop(audio.currentTime + at + 0.18);
    }
  } catch {
    toast("This browser cannot play the alarm sound.");
  }
}

function showSound() {
  $("sound").textContent = muted ? "Sound off" : "Sound on";
  $("sound").setAttribute("aria-pressed", String(!muted));
}

function toggleSound() {
  muted = !muted;
  localStorage.setItem("sound", muted ? "0" : "1");
  showSound();
  beep();     // hearing it confirms it works (and browsers only allow sound after a click or key)
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("theme", theme);
  $("theme").textContent = theme === "dark" ? "Light theme" : "Dark theme";
}

function fullScreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen().catch(() => toast("Full screen is not available here."));
}

function setLink(up) {
  $("link").textContent = up ? "Connected" : "Disconnected";
  $("link").classList.toggle("up", up);
}

function offline() {
  setLink(false);
  monitor.disconnected();
  demo.disconnected();
  $("delay").textContent = "";
}

function receive(message) {
  lastMessage = performance.now();
  const s = message.status;
  setLink(true);
  $("camera-name").textContent = s.camera;
  $("clock").textContent = message.server_time;
  $("delay").textContent = s.delay_s === null || s.delay_s === undefined ? "" : `Delay ${s.delay_s.toFixed(1)} s`;
  const was = demo.isDemo();
  demo.update(message, beep);
  if (!demo.isDemo()) monitor.update(message, beep);
  if (demo.isDemo() !== was) route();
  const key = JSON.stringify(message.recent.map((r) => [r.id, r.level, r.review, r.status]));
  if (key !== listKey) {
    listKey = key;
    if (location.hash === "#incidents") incidents.showList();
  }
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.addEventListener("message", (event) => receive(JSON.parse(event.data)));
  socket.addEventListener("close", () => { offline(); setTimeout(connect, 1500); });
}

window.addEventListener("hashchange", route);
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName) && event.target.type !== "checkbox") return;
  const key = event.key.toLowerCase();
  if (key === "a") monitor.acknowledge();
  else if (key === "f") fullScreen();
  else if (key === "m") toggleSound();
  else if (demo.isDemo()) {
    if (key === "r") demo.replay();
    else if (key === "u") demo.choose();
    else if (/^[1-9]$/.test(key)) { if (Number(key) <= 5) { location.hash = "#demo"; demo.play(Number(key) - 1); } }
  } else if (key === "r") monitor.playScene(0, true);
  else if (/^[1-9]$/.test(key)) monitor.playScene(Number(key) - 1);
});
// a connection that stays open but says nothing is as bad as a closed one
setInterval(() => { if (performance.now() - lastMessage > STALE_MS) offline(); }, 1000);

$("sound").addEventListener("click", toggleSound);
$("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
$("full").addEventListener("click", fullScreen);
showSound();
setTheme(localStorage.getItem("theme") || "dark");
monitor.start();
demo.start();
route();
connect();
