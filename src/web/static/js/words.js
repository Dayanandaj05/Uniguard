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

// Scores are shown from 0 to 100, rounded down: a score just under 1 must not read as certain.
export const score = (v) => Math.floor(v * 100);

export function who(ids) {
  const list = String(ids || "").split(",").filter((t) => t && t !== "None");
  if (!list.length) return "Could not tell who";
  if (list.length === 1) return `Person ${list[0]}`;
  if (list.length > 3) return `People ${list.slice(0, 3).join(", ")} and others`;
  return `People ${list.slice(0, -1).join(", ")} and ${list[list.length - 1]}`;
}
