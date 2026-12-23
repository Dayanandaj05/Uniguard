// Small DOM and network helpers. Text from the server is always set as text, never parsed as HTML.
const SVG = "http://www.w3.org/2000/svg";

export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "class") el.className = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) el.append(child);
  }
  return el;
}

export function svg(tag, attrs = {}) {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

export function icon(name) {
  const el = svg("svg", { class: "icon", "aria-hidden": "true" });
  el.append(svg("use", { href: `#i-${name}` }));
  return el;
}

export function chip(level) {
  const name = { Critical: "critical", Potential: "potential", Watch: "watch" }[level] || "off";
  return h("span", { class: `chip ${name}` }, icon(name), level);
}

export async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("No connection to UniGuard.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `The request failed (${response.status}).`);
  return body;
}

let toastTimer;
export function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 6000);
}

export const clockTime = (iso) => (iso ? iso.slice(11, 19) : "");
export const dayTime = (iso) => (iso ? `${iso.slice(0, 10)} ${iso.slice(11, 19)}` : "");
export const person = (ids) => {
  const list = String(ids || "").split(",").filter((t) => t && t !== "None");
  if (!list.length) return "No one singled out";
  // a long incident collects many tracker IDs (a person can get a new one); the guard needs the first few
  const more = list.length > 3 ? ` and ${list.length - 3} more tracker IDs` : "";
  return `ID ${list.slice(0, 3).join(", ")}${more}`;
};
