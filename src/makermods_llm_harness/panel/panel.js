"use strict";

const $ = selector => document.querySelector(selector);
const token = location.hash.slice(1);
let view, pending = null, stopping = false, sequence = 0, freshUntil = 0;
let report = "Check both views before moving.", warning = false;
let previous, grasp, checked, checking = false, checkId = 0, retry;
let waiting = [], paused = false, continuation, continueUntil, origin, expected;
const connection = $("#connection"), feedback = $("#feedback"), queue = $("#queue");
const figures = [...document.querySelectorAll("figure")];
const axes = ["X", "Y", "Z", "Pitch", "Yaw", "Roll"];
const labels = [["Back", "Forward"], ["Right", "Left"], ["Lower", "Lift"],
  ["Tilt down", "Tilt up"], ["Turn right", "Turn left"], ["Twist ↶", "Twist ↷"]];

for (const [i, axis] of axes.entries()) {
  const linear = i < 3;
  const sizes = linear ? [2, 5, 10, 25, 50] : [1, 5, 10, 15, 30];
  const row = document.createElement("div");
  row.className = "axis";
  row.innerHTML = "<div><span></span><b></b><span></span></div><div></div>";
  row.querySelector("b").textContent = axis;
  for (const [side, sign] of ["-", "+"].entries()) {
    const direction = labels[i][side];
    row.querySelectorAll("span")[side].textContent = side ? direction + " +" : "− " + direction;
    for (const size of side ? sizes : [...sizes].reverse()) {
      const button = document.createElement("button");
      button.dataset.command = axis.toLowerCase() + sign;
      button.dataset.size = size;
      button.disabled = true;
      button.textContent = (side ? "+" : "−") + size;
      button.ariaLabel = axis + (side ? " plus " : " minus ") + size + (linear ? " mm " : "° ") + direction;
      row.lastChild.append(button);
    }
  }
  $(linear ? "#move .rows" : "#rotate .rows").append(row);
  const tr = $("#pose").insertRow();
  tr.insertCell().textContent = axis;
  for (let col = 0; col < 3; col++) tr.insertCell().textContent = "—";
}
const buttons = [...document.querySelectorAll("[data-command]")];
const jog = command => ["x+", "x-", "y+", "y-", "z+"].includes(command);
const values = p => [...p.xyz.map(v => v * 1000), p.pitch_deg, p.yaw_deg, p.roll_deg];
const mm = xyz => xyz.map(v => Math.round(v * 1000)).join(" / ");
const wrap = deg => (deg + 540) % 360 - 180;
const show = (v, i) => Number(v.toFixed(1)) + (i < 3 ? "" : "°");
const speed = () => Number($("#speed").value) || null;
const ready = () => view && !view.reason && !view.busy && !pending && !stopping && performance.now() < freshUntil;
const room = () => view?.arm?.clearance_m > view?.queue_floor && view.base_yaw != null;

function label({command, size}) {
  if (!size) return command === "down" ? "Point down" : command[0].toUpperCase() + command.slice(1);
  return command.toUpperCase().replace("-", "−") + size + (command.length === 2 ? " mm" : "°");
}

function updateQueue() {
  $("#clear").hidden = !waiting.length;
  $("#resume").hidden = !paused || !waiting.length;
  $("#resume").disabled = !ready() || !room();
  let text = "Single steps";
  if (view?.arm.enabled && !room() && view.queue_floor)
    text += " · queue above " + Math.ceil(view.queue_floor * 1000) + " mm clearance";
  if (queue.checked && view) {
    const xyz = [...(view.arm.motion?.target.xyz || origin || view.arm.tool.xyz)];
    const yaw = view.base_yaw;
    const commands = pending?.batch && !view.arm.motion ? [pending, ...waiting] : waiting;
    for (const {command, size} of commands) {
      const d = size / 1000 * (command.endsWith("+") ? 1 : -1);
      if (command[0] === "z") xyz[2] += d;
      else {
        const angle = yaw + (command[0] === "y" ? Math.PI / 2 : 0);
        xyz[0] += d * Math.cos(angle);
        xyz[1] += d * Math.sin(angle);
      }
    }
    text = (paused ? "Paused · " : "") + waiting.length + "/2 pending · XYZ ≈ " + mm(xyz) + " mm";
  } else if (waiting.length) text = "Paused · " + waiting.length + " pending";
  $("#prediction").textContent = text;
}

function clearQueue() {
  queue.checked = paused = false;
  waiting = [];
  continuation = origin = expected = null;
  updateQueue();
}

function status() {
  const expired = performance.now() >= freshUntil;
  const busy = pending || stopping || view?.busy;
  const enabled = view?.arm.enabled === true;
  const pitch = view?.arm.tool.pitch_deg;
  const idle = ready() && !waiting.length;
  const canQueue = pending?.batch && !stopping && queue.checked && room() && !expired && !paused &&
    !view.reason && waiting.length < pending.capacity;
  for (const button of buttons) {
    const key = button.dataset.command;
    const atLimit = (pitch <= -90 && ["down", "pitch-"].includes(key)) || (pitch >= 90 && key === "pitch+");
    button.disabled = !(idle || (canQueue && jog(key))) || (!enabled && key !== "home") || atLimit;
  }
  $("#check").disabled = !idle || !enabled || checking;
  $("#apply").disabled = !idle || !enabled || !checked;
  $("#speed").disabled = Boolean(busy || waiting.length);
  queue.disabled = Boolean(busy || waiting.length || !enabled || !room() || !ready());
  if (!pending && !waiting.length && !room()) queue.checked = false;
  connection.classList.toggle("live", Boolean(idle));
  connection.textContent = stopping ? "Stopping" : expired ? (view ? "Updating" : "Offline") :
    busy ? "In progress" : paused || view.reason ? "Paused" : enabled ? "Ready" : "Idle";
  feedback.textContent = view?.reason || (idle && !enabled && !warning ? "Workspace clear? Home enables the arm and moves it to ready." : report);
  feedback.classList.toggle("warning", warning || Boolean(view?.reason));
  updateQueue();
}

function telemetry(arm) {
  const motion = arm.motion || previous?.motion;
  const live = values(arm.tool);
  const goal = motion?.target && values(motion.target);
  for (const [i, row] of [...$("#pose").rows].entries()) {
    row.cells[1].textContent = show(live[i], i);
    row.cells[2].textContent = goal ? show(goal[i], i) : "—";
    const diff = goal ? goal[i] - live[i] : 0;
    row.cells[3].textContent = goal ? show(i < 3 ? diff : wrap(diff), i) : "—";
  }
  $("#path").value = motion?.progress || 0;
  const elapsed = motion?.elapsed_s;
  const eta = motion?.progress > 0.1 ? elapsed * (1 / motion.progress - 1) : motion?.seconds;
  $("#timing").textContent = arm.motion ? elapsed.toFixed(1) + "s · " +
    (motion.progress >= 1 ? "Settling" : "~" + Math.ceil(eta) + "s left") :
    pending ? label(pending) + "…" : elapsed != null ? "Last · " + elapsed.toFixed(1) + "s" : "mm / deg";
  $("#residual").textContent = arm.motion ?
    Math.round(motion.progress * 100) + "% sent · " + motion.speed_deg_s + "°/s cap · plan " + motion.seconds.toFixed(1) + "s" :
    motion?.position_m != null ? "Last error · " + (1000 * motion.position_m).toFixed(1) + " mm · " + motion.angle_deg.toFixed(1) + "°" :
    "XYZ in mm · angles in degrees";
  $("#motors").textContent = arm.enabled === null ? "Motors unknown" : arm.enabled ? "Motors on" : "Motors off";
  $("#clearance").textContent = arm.clearance_m == null ? "Unknown" : Math.round(1000 * arm.clearance_m) + " mm";
  $("#gap").value = arm.gripper;
  const aperture = Math.round(Math.max(0, Math.min(1, arm.gripper)) * 100);
  $("#opening").textContent = aperture + "% open" + (arm.gripper_target == null ? "" : " / " + Math.round(100 * arm.gripper_target) + "% set");
  const suspect = grasp?.holding && Math.abs(arm.gripper - grasp.opening) > 0.05;
  $("#grasp").textContent = pending && ["open", "close"].includes(pending.command) ? "Jaws moving…" :
    !arm.enabled ? "Motors off" : !grasp ? "Grip unverified" : !grasp.settled ? "Jaws unsettled" :
    suspect ? "Gap changed · check for slip" :
    grasp.target === 1 ? "Last action · opened" : grasp.holding ? "Possible grasp · verify lift" : "No grasp detected";
  $("#grasp").classList.toggle("warning", Boolean(suspect || (grasp && !grasp.settled) ||
    (grasp?.target === 0 && !grasp.holding)));
  $("#jawNote").textContent = suspect ? "Check the load before moving further." : grasp?.target === 0 ? (grasp.holding ?
    "Check both views during a small lift. A gap alone cannot confirm a secure grip." :
    "Check for snags. Lift clear before reopening so the jaws cannot tip the object.") :
    "Measured travel / requested travel. Check jaw depth in both views.";
  if (arm.gripper < 0 || arm.gripper > 1)
    $("#jawNote").textContent += " Raw reading " + (arm.gripper * 100).toFixed(1) + "%.";
  const {pitch_deg: pitch, yaw_deg: yaw, roll_deg: roll} = arm.tool;
  const rad = Math.PI / 180;
  const gapHeading = yaw + Math.atan2(Math.cos(roll * rad), -Math.sin(pitch * rad) * Math.sin(roll * rad)) / rad;
  $("#angleNote").textContent = Math.abs(pitch) > 80 ?
    "Jaw line " + (Math.round(gapHeading) + 360) % 180 + "° from world X. Near vertical, yaw and roll can jump together." :
    "Pitch tilts the tips. Yaw turns the heading. Roll twists the jaws and any load.";
}
async function api(path, body) {
  const options = {headers: {Authorization: "Bearer " + token}, cache: "no-store"};
  if (body) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    if (path === "/stop") options.signal = AbortSignal.timeout(8000);
    else options.body = JSON.stringify(body);
  } else {
    options.signal = AbortSignal.timeout(3000);
  }
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Session unavailable");
  return data;
}
function offline(reason) {
  view = null;
  if (waiting.length || pending?.batch) paused = true;
  for (const cell of document.querySelectorAll("#pose td:not(:first-child)")) cell.textContent = "—";
  $("#gap").value = $("#path").value = 0;
  $("#timing").textContent = $("#grasp").textContent = "No live state";
  $("#residual").textContent = "—";
  for (const canvas of document.querySelectorAll("canvas")) canvas.hidden = true;
  freshUntil = 0;
  for (const figure of figures) {
    figure.querySelector("img").hidden = true;
    figure.querySelector(".image span").textContent = "No live picture";
    figure.querySelector(".feed").textContent = "Offline";
    figure.querySelector(".feed").classList.remove("live");
  }
  $("#motors").textContent = "Motors —";
  $("#clearance").textContent = $("#opening").textContent = "—";
  status();
  feedback.textContent = reason;
}
const rates = figures.map(() => ({since: 0, count: 0, fps: null}));
let latest = 0, lastUDP = -Infinity, peer;

function display(data, start, transport) {
  const now = performance.now();
  if (start <= latest || now - start >= 1000) return;
  latest = start;
  if (transport === "UDP") lastUDP = now;
  $("#mode").textContent = data.simulation ? "Simulation" : "Session";
  $("#mode").classList.toggle("real", !data.simulation);
  $("#name").textContent = data.robot + " / " + data.name;
  if (data.simulation) {
    $("#safety").textContent = "Simulated Metal arm · Red cube at X 280, Y 0 mm";
  }
  const arm = data.arm;
  if (!arm) return offline(data.reason);
  if (previous && data.step !== previous.step && !pending) previous = grasp = null;
  if (checked && (checked.step !== data.step || checked.generation !== data.generation)) resetPlan();
  telemetry(arm);
  const limits = data.limits;
  $("#limits").textContent = limits?.max_speed_deg_s ?
    limits.max_speed_deg_s + "°/s max · " + limits.slow_speed_deg_s + "°/s below " +
    Number((limits.slow_zone_m * 1000).toFixed(1)) + " mm · " + limits.max_excursion_deg + "°/joint per jog" : "";
  for (const [i, frame] of data.feeds.entries()) {
    const figure = figures[i];
    const picture = figure.querySelector("img");
    const badge = figure.querySelector(".feed");
    const live = Boolean(frame.jpeg_base64 || frame.image);
    const rate = rates[i];
    if (transport !== rate.transport || !live) {
      Object.assign(rate, {since: now, count: 0, fps: null, transport});
    }
    if (live && (frame.stamp == null || frame.stamp !== rate.stamp)) rate.count++;
    rate.stamp = frame.stamp;
    if (now - rate.since >= 1000) {
      rate.fps = Math.round(rate.count * 1000 / (now - rate.since));
      rate.since = now;
      rate.count = 0;
    }
    figure.querySelector("small").textContent = frame.name;
    badge.classList.toggle("live", live);
    badge.textContent = live ? transport + (rate.fps === null ? "" : " · " + rate.fps + " fps") : "Offline";
    figure.querySelector(".image span").textContent = live ? "" : frame.error || "No image";
    picture.hidden = !live;
    if (picture.src.startsWith("blob:")) URL.revokeObjectURL(picture.src);
    if (frame.image) picture.src = URL.createObjectURL(frame.image);
    else if (live) picture.src = "data:image/jpeg;base64," + frame.jpeg_base64;
  }
  view = data;
  freshUntil = start + 1000 * (1 - data.age_s);
  if (waiting.length || pending?.batch) {
    if (data.stale || now >= freshUntil) paused = true;
    if (arm.enabled !== true || arm.fault || !room()) {
      clearQueue();
      report = "Queue cleared. Verify the arm and clearance.";
      warning = true;
    }
  }
  renderGuides(data);
  advance();
  status();
}

function receive({data}) {
  const packet = new DataView(data);
  const start = packet.getFloat64(0);
  const end = 12 + packet.getUint32(8);
  const preview = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 12, end - 12)));
  let offset = end;
  for (const feed of preview.feeds) {
    if (feed.length) feed.image = new Blob([new Uint8Array(data, offset, feed.length)], {type: "image/jpeg"});
    offset += feed.length;
  }
  display(preview, start, "UDP");
}

async function connect() {
  if (!window.RTCPeerConnection || !token) return;
  const pc = peer = new RTCPeerConnection({iceServers: []});
  const channel = pc.createDataChannel("preview", {ordered: false, maxRetransmits: 0});
  channel.binaryType = "arraybuffer";
  channel.onmessage = receive;
  const started = performance.now();
  const timer = setInterval(() => {
    if (pc.connectionState === "failed" || performance.now() - Math.max(started, lastUDP) > 5000) {
      clearInterval(timer);
      pc.close();
      setTimeout(connect, 10000);
    } else if (channel.readyState === "open" && !channel.bufferedAmount) {
      const tick = new DataView(new ArrayBuffer(8));
      tick.setFloat64(0, performance.now());
      channel.send(tick.buffer);
    }
  }, 25);
  try {
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    const answer = await api("/offer", offer);
    if (answer.available === false) {
      clearInterval(timer);
      pc.close();
      return;
    }
    await pc.setRemoteDescription(answer);
  } catch {
    pc.close();
  }
}

async function refresh() {
  const start = performance.now();
  if (start - lastUDP < 500) return setTimeout(refresh, 100);
  const epoch = sequence;
  try {
    const data = await api("/preview");
    if (epoch === sequence && start > lastUDP) display(data, start, "TCP");
  } catch (error) {
    if (epoch === sequence && start > lastUDP) offline(error.message);
  }
  setTimeout(refresh, Math.max(5, 50 - (performance.now() - start)));
}

function resetPlan(message = "Check time and reach without moving.") {
  checkId++;
  checking = false;
  checked = retry = null;
  $("#apply").hidden = true;
  $("#plan").textContent = message;
}

async function preview(request) {
  if (!ready() || waiting.length) return;
  resetPlan("Checking path…");
  const id = checkId;
  const {step, revision, generation} = view;
  checking = true;
  status();
  try {
    const result = await api("/check", {...request, step, revision});
    if (id !== checkId) return;
    if (!ready() || view.step !== step || view.generation !== generation) return resetPlan("State changed. Preview again.");
    const option = result.ok ? result : result.suggestion;
    if (!option) return resetPlan(result.message || "No checked path. Choose a smaller change.");
    const text = result.ok ? label(request) : "Smaller step · " + label(option);
    const target = option.target;
    const pose = !target ? "" : request.command.length === 2 ? " · XYZ " + mm(target.xyz) + " mm" :
      " · P/Y/R " + values(target).slice(3).join("/") + "°";
    $("#plan").textContent = text + pose + (option.seconds == null ? "" : " · ~" + option.seconds.toFixed(1) +
      "s · " + option.speed_deg_s + "°/s · " + option.margin_joint + " margin " + option.margin_deg + "°");
    $("#plan").title = result.message;
    if (!result.ok) {
      report = result.message;
      warning = true;
    }
    checked = {step, generation, ticket: option.ticket, command: option.command || request.command,
      size: option.size || request.size, expires: performance.now() + 29000};
    $("#apply").textContent = "Move " + label(checked);
    $("#apply").hidden = false;
  } catch (e) {
    if (id === checkId) resetPlan(e.message);
  } finally {
    if (id === checkId) checking = false;
    status();
  }
}

function resultText(result, name) {
  const short = result.contact?.short_m ?? result.error?.short_m;
  const gap = short > 0 ? " · " + Math.round(short * 1000) + " mm short" : "";
  warning = result.status !== "done" || !!result.contact || result.motion?.position_m > 0.005;
  let advice = "Check both views. Clearance is the lowest modeled point above the table. Objects and tray are excluded.";
  if (result.status === "fault") {
    report = result.message || "Fault. Verify the arm.";
    advice = "Check the arm and controller before continuing. A hold may have failed.";
  } else if (result.contact) {
    report = "Descent held on inferred contact" + gap;
    advice = "Tracking stalled. Check for an obstruction above the table. Back away and realign before lowering.";
  } else if (result.status === "stopped" && result.error?.ended_short) {
    report = name + " held" + gap;
    advice = "Inspect for sag, load or obstruction. Check the measured pose and try a smaller step only if clear.";
  } else if (result.grip && result.status === "done") {
    report = result.grip.target === 1 ? "Opened · verify release" : result.grip.holding ?
      "Jaws stopped early · possible grasp" : "No grasp detected · inspect before opening";
    warning = result.grip.target === 0 && !result.grip.holding;
  } else {
    report = result.message || name + (warning ? " · check residual" : " complete");
    if (result.status === "rejected") advice = "Target refused. Try a checked smaller step or change the approach.";
  }
  $("#advice").textContent = advice;
}

async function send(request) {
  const stop = request.command === "stop";
  if (stop ? stopping : !ready()) return;
  const epoch = ++sequence;
  resetPlan();
  if (stop) {
    stopping = true;
    clearQueue();
  } else {
    pending = request;
    if (typeof request.batch !== "string") origin = view.arm.tool.xyz;
    expected = {step: view.step + 1, generation: view.generation};
  }
  const name = label(request);
  report = stop ? "Requesting a hold…" : name + " requested…";
  warning = false;
  status();
  try {
    const result = await api(stop ? "/stop" : "/move", stop ? {} :
      {...request, revision: view.revision, step: view.step});
    if (epoch !== sequence) return;
    previous = result;
    if (result.grip || ["home", "rest", "open", "close"].includes(request.command)) grasp = result.grip;
    resultText(result, name);
    if (result.next && waiting.length && request.batch && !result.contact && result.status === "done") {
      continuation = result.next;
      continueUntil = performance.now() + 14000;
      origin = result.motion.target.xyz;
    } else {
      if (waiting.length) {
        report += " · queue cleared";
        warning = true;
      }
      clearQueue();
      if (result.status === "rejected" && (request.size || request.command === "down") && !request.ticket)
        retry = {command: request.command, size: request.size, speed: request.speed, step: result.step};
    }
  } catch (error) {
    if (epoch === sequence) {
      clearQueue();
      warning = true;
      report = error.message;
    }
  } finally {
    if (stop) stopping = false;
    else pending = null;
    if (sequence === epoch) ++sequence;
    latest = performance.now();
    freshUntil = 0;
    status();
  }
}

function advance() {
  if (expected && (view.generation !== expected.generation || view.step > expected.step || view.arm.fault)) {
    if (waiting.length) {
      report = "Queue cleared. Another action, stop or fault intervened.";
      warning = true;
    }
    clearQueue();
  }
  if (!ready() || document.hidden) return;
  if (retry) {
    const request = retry;
    retry = null;
    if (view.step === request.step) preview(request);
  }
  if (!waiting.length || paused || !continuation) return;
  if (!room() || view.step !== expected.step || !view.arm.enabled) {
    clearQueue();
    report = "Pose or clearance changed. Queue cleared.";
    warning = true;
    return;
  }
  const next = waiting.shift();
  next.batch = continuation;
  continuation = null;
  send(next);
}

for (const button of buttons) button.onclick = () => {
  if (button.disabled) return;
  const request = {command: button.dataset.command, size: Number(button.dataset.size) || undefined, speed: speed()};
  if (pending) {
    if (!pending.batch || !jog(request.command) || waiting.length >= pending.capacity || !room() || paused) return;
    request.capacity = pending.capacity - waiting.length - 1;
    waiting.push(request);
    status();
  } else if (!waiting.length) {
    if (queue.checked && jog(request.command) && room()) Object.assign(request, {batch: true, capacity: 2});
    else clearQueue();
    send(request);
  }
};
$("#stop").onclick = () => send({command: "stop"});
$("#clear").onclick = () => { clearQueue(); status(); };
$("#resume").onclick = () => { paused = false; advance(); status(); };
queue.onchange = status;
$("#check").onclick = () => {
  const axis = $("#axis").value;
  const amount = $("#amount").valueAsNumber;
  const max = axis.length === 1 ? 150 : 180;
  if (axis !== "down" && (!Number.isInteger(amount) || !amount || Math.abs(amount) > max))
    return resetPlan("Enter a signed whole amount from 1 to " + max + ".");
  preview(axis === "down" ? {command: "down", speed: speed()} :
    {command: axis + (amount > 0 ? "+" : "-"), size: Math.abs(amount), speed: speed()});
};
$("#apply").onclick = () => {
  if (checked && ready() && !waiting.length) {
    clearQueue();
    send(checked);
  }
};
for (const input of [$("#axis"), $("#amount"), $("#speed")]) input.oninput = () => {
  $("#amount").hidden = $("#axis").value === "down";
  resetPlan();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden && (waiting.length || pending?.batch)) paused = true;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !event.repeat) send({command: "stop"});
  if (event.repeat && ["Enter", " "].includes(event.key)) event.preventDefault();
});
setInterval(() => {
  if (continuation && performance.now() >= continueUntil) {
    clearQueue();
    report = "Queue expired. Check the workspace before moving.";
    warning = true;
    status();
  }
  if (checked && performance.now() >= checked.expires) resetPlan("Target expired. Preview again.");
  if (freshUntil && performance.now() >= freshUntil) offline("Camera update overdue. Waiting for a fresh view.");
  if ((waiting.length || pending?.batch) && performance.now() - latest >= 1000) {
    paused = true;
    status();
  }
}, 100);
connect();
refresh();
