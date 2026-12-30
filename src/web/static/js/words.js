// What each alert means for the person watching, in plain words.
const POSTURES = { "lying down": "Person lying down", "hands covering face": "Person covering their face",
  "raising hands": "Person with both hands raised", crouching: "Person crouching",
  "Calling for help": "Someone may be calling for help", "Person down, not moving": "Person down and not moving",
  "Protective posture": "Person covering their face or head", "Sudden running": "Several people suddenly running" };

const RULES = {
  "Zone entry": ["Someone entered a zone", "Check who is there."],
  "Loitering": ["Someone is staying too long", "Look and see whether they need help or are up to something."],
  "After hours": ["Someone is here outside hours", "Check who is there."],
  "Object left": ["Object left behind", "Look for its owner. Do not touch it if nobody claims it."],
  "Object removed": ["Something has been removed", "Check what is missing."],
};

export function headline(incident) {
  if (RULES[incident.module]) return RULES[incident.module][0];
  if (incident.module === "Violence") return incident.level === "Critical" ? "Violence" : "Possible violence";
  if (incident.module === "Suspicious activity") return "Behaviour to watch";
  if (incident.category === "fall") return "Possible fall";
  return POSTURES[incident.category] || "Person in distress";
}

export function action(incident) {
  if (RULES[incident.module]) return RULES[incident.module][1];
  if (incident.level === "Watch") return incident.person && incident.person !== "None"
    ? "Keep an eye on this person. This is not an alarm." : "Keep an eye on the picture. This is not an alarm.";
  if (incident.module === "Violence") {
    return incident.level === "Critical" ? "Look at the picture now and send help."
      : "Watch the picture closely and be ready to send help.";
  }
  if (incident.category === "fall") return "Check on the person now. If they are hurt, call first aid.";
  if (incident.category === "Person down, not moving") return "Go to the person now. If they do not answer, call first aid.";
  if (incident.category === "Sudden running") return "Look at what they are running from.";
  return "Check on the person.";
}

// What the band says when there is no fresh decision. None of these is ever green.
export const NOT_WATCHING = {
  CONNECTION: ["wait", "No connection to UniGuard", "Nothing on this screen is current. Check that the program is running."],
  OFFLINE: ["off", "Camera offline", "Nothing is being watched. Check the camera and its cable or network."],
  FROZEN: ["off", "Picture frozen", "The camera keeps sending the same picture. Check the camera."],
  BLACK: ["off", "Picture is black", "Check that the lens is not covered and the light is on."],
  STARTING: ["wait", "Starting", "Not watching yet. The first decision takes a few seconds."],
  DELAYED: ["wait", "Decisions are late", "Look at the live picture yourself until this clears."],
  ENDED: ["off", "Recording ended", "Nothing is being watched now."],
  STOPPED: ["off", "Stopped", "Nothing is being watched now."],
  "NO CAMERA": ["off", "No camera connected", "You can still review recordings. Start UniGuard with a source to watch live."],
};

export function who(ids) {
  const list = String(ids || "").split(",").filter((t) => t && t !== "None");
  if (!list.length) return "Could not tell who";
  if (list.length === 1) return `Person ${list[0]}`;
  if (list.length > 3) return "Several people";   // tracker numbers change in a long incident: a list of them helps nobody
  return `People ${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`;
}

// Who an alert is about. For violence only the hiding test may name anybody.
export function subject(incident) {
  if (incident.module !== "Violence") return who(incident.person);
  if (!incident.who || !incident.who.named) return Object.keys(incident.evidence || {}).length ? "Could not tell who" : "Checking who";
  return who(incident.who.named.join(","));
}

function hiding(found) {
  if (!found || !found.named) return "";
  if (!found.people_tested.length) return " No person could be followed, so it is not possible to tell who.";
  if (!found.named.length) return " Hiding people did not lower it clearly more than hiding other areas, so it is not possible to tell who.";
  const [full, hidden] = pair(found.score, found.hidden_score);
  const [, elsewhere] = pair(found.score, found.elsewhere_score);
  return ` Hiding ${who(found.named.join(",")).replace(/^P/, "p")} lowers it from ${full} to ${hidden}; `
    + `hiding other areas of the same size leaves it at ${elsewhere} or more.`;
}

const SIGN_KEYS = { "Calling for help": "help", "Person down, not moving": "down", "Protective posture": "protective" };

// A stored reason for reading: no model names, "person" for the tracker's "ID".
export function plain(reason) {
  const text = String(reason || "").replace(/ \(VideoMAE(?:[^()]|\([^()]*\))*\)/, "").replace(/\bID (\d+)/g, "person $1");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// One plain sentence for why. The stored reason (with model names) stays in the incident record.
export function why(incident) {
  if (incident.module === "Violence" && incident.peak_score !== null && incident.threshold !== null) {
    const [seen, limit] = pair(incident.peak_score, incident.threshold);
    return `The violence score reached ${seen} out of 100. The alert limit is ${limit}.` + hiding(incident.who);
  }
  if (incident.category === "fall" && incident.peak_score !== null) {
    const name = incident.person && incident.person !== "None" ? who(incident.person) : "Someone";
    const limit = incident.threshold === null ? "" : ` The alert limit is ${Math.floor(incident.threshold * 100)}.`;
    return `${name} appears to have fallen. The fall score reached ${Math.floor(incident.peak_score * 100)} out of 100.${limit}`;
  }
  const counts = incident.settings?.sign_seconds?.[SIGN_KEYS[incident.category]];
  const limit = counts ? ` It counts after ${counts} seconds.` : "";
  const text = String(incident.reason || "").replace(/\bID (\d+)/g, "Person $1").replace(/ the zone 'zone'/, " the marked zone");
  return text.charAt(0).toUpperCase() + text.slice(1).replace(/([^.])$/, "$1.") + limit;
}

// Two scores out of 100, with as many decimals as it takes to show which is larger.
export function pair(a, b) {
  for (const digits of [0, 1, 2]) {
    const f = 10 ** digits;
    const out = [a, b].map((v) => (Math.floor(v * 100 * f) / f).toFixed(digits));
    if (out[0] !== out[1] || a === b) return out;
  }
  return [(100 * a).toFixed(2), (100 * b).toFixed(2)];
}

// The big word on the Live screen: short enough to read across a room.
const SHORT = { "Calling for help": "Calling for help", "Person down, not moving": "Person down", "Protective posture": "Hands over face",
  "hands covering face": "Hands over face", "lying down": "Lying down", "raising hands": "Hands raised", crouching: "Crouching" };
const SHORT_RULES = { "Zone entry": "Zone entry", "Loitering": "Staying too long", "After hours": "After hours" };
export const shortName = (incident) => SHORT_RULES[incident.module] || SHORT[incident.category] || headline(incident);
