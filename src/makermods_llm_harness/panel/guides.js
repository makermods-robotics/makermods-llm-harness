"use strict";

const arrows = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"];
const directions = ["Top +X", "Top +Y", "Wrist tool +X", "Wrist tool +Y"].map(name => {
  const label = document.createElement("label");
  label.textContent = name + " ";
  const select = document.createElement("select");
  select.add(new Option("?", ""));
  for (const [i, text] of arrows.entries()) select.add(new Option(text, i));
  label.append(select);
  document.querySelector("#directions").append(label);
  return select;
});
let marker, binding;
const guides = document.querySelector("#guides");
document.querySelector("#setup").onclick = event => {
  guides.hidden = !guides.hidden;
  event.currentTarget.setAttribute("aria-expanded", !guides.hidden);
};
document.querySelector("#resetGuides").onclick = () => { binding = null; };

function imageBox(canvas) {
  const img = canvas.parentElement.querySelector("img");
  const scale = Math.min(canvas.clientWidth / img.naturalWidth, canvas.clientHeight / img.naturalHeight);
  const w = img.naturalWidth * scale, h = img.naturalHeight * scale;
  return {w, h, x: (canvas.clientWidth - w) / 2, y: (canvas.clientHeight - h) / 2};
}

document.querySelectorAll("canvas")[1].onclick = event => {
  if (guides.hidden) return;
  const box = imageBox(event.target);
  const x = (event.offsetX - box.x) / box.w, y = (event.offsetY - box.y) / box.h;
  if (x >= 0 && x <= 1 && y >= 0 && y <= 1) marker = [x, y];
};

function projection(tool, yaw, basis) {
  const [p, y, r] = [tool.pitch_deg, tool.yaw_deg, tool.roll_deg].map(v => v * Math.PI / 180);
  // Project the base axes onto the rotating tool X/Y plane, then onto screen directions.
  return [yaw, yaw + Math.PI / 2].map(angle => {
    const x = Math.sin(angle - y), z = -Math.sin(p) * Math.cos(angle - y);
    const u = x * Math.cos(r) + z * Math.sin(r), v = -x * Math.sin(r) + z * Math.cos(r);
    if (Math.hypot(u, v) < 0.3) return null;
    return Math.atan2(u * Math.sin(basis[0]) + v * Math.sin(basis[1]),
      u * Math.cos(basis[0]) + v * Math.cos(basis[1]));
  });
}

function renderGuides(data) {
  const ids = JSON.stringify([data.robot, data.name, data.sources, data.feeds.map(f => f.name), data.simulation]);
  const confirmed = $("#confirmed");
  if (ids !== binding) {
    binding = ids;
    confirmed.checked = data.simulation;
    marker = data.simulation ? [0.5, 0.5] : null;
    directions.forEach((select, i) => select.value = data.simulation ? [6, 4, 4, 6][i] : "");
    $("#sources").textContent = data.feeds.map((f, i) => f.name + " · " +
      (data.sources?.[i] || (data.simulation ? "simulated" : "source unknown"))).join(" / ");
  }
  const mismatch = ["left_wrist", "right_wrist"].includes(data.feeds[1].name) &&
    data.feeds[1].name !== data.name + "_wrist";
  $("#setup").textContent = confirmed.checked ? "Camera guides" : mismatch ? "Verify side" : "Check cameras";
  $("#setup").classList.toggle("warning", !confirmed.checked);
  for (const [i, figure] of figures.entries()) {
    const canvas = figure.querySelector("canvas");
    const img = figure.querySelector("img");
    canvas.hidden = img.hidden;
    const caption = figure.querySelector(".caption");
    if (img.hidden || !img.naturalWidth) { caption.textContent = "Awaiting live image"; continue; }
    canvas.width = canvas.clientWidth * devicePixelRatio;
    canvas.height = canvas.clientHeight * devicePixelRatio;
    const ctx = canvas.getContext("2d");
    ctx.scale(devicePixelRatio, devicePixelRatio);
    const box = imageBox(canvas);
    ctx.shadowBlur = 3;
    ctx.shadowColor = "#000";
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#96ffda";
    if (i) {
      const [x, y] = marker || [0.5, 0.5];
      ctx.save();
      ctx.translate(box.x + x * box.w, box.y + y * box.h);
      if (!marker) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(0, 0, 11, 0, Math.PI * 2);
      for (let j = 0; j < 4; j++) {
        ctx.moveTo(8, 0); ctx.lineTo(18, 0); ctx.rotate(Math.PI / 2);
      }
      ctx.stroke();
      ctx.restore();
    }
    const basis = directions.slice(i * 2, i * 2 + 2).map(s => s.value === "" ? null : s.value * Math.PI / 4);
    const mapped = confirmed.checked && !basis.includes(null) && Math.abs(Math.cos(basis[0] - basis[1])) < 0.01;
    const angles = !mapped ? [] : !i ? basis :
      data.base_yaw == null ? [] : projection(data.arm.tool, data.base_yaw, basis);
    const note = i ? (marker ? "Jaw reference" : "Image center only") : (data.simulation ? "100 mm grid" : "Raw top view");
    if (!confirmed.checked) {
      caption.textContent = (i && mismatch ? "Side mismatch · verify mount" : "Mount unverified") + " · " + note;
      continue;
    }
    const text = angles.map((angle, j) => {
      const key = j ? "+Y" : "+X";
      if (angle == null) return key + " depth";
      const cx = box.x + 40, cy = box.y + box.h - 40;
      const dx = Math.cos(angle), dy = Math.sin(angle);
      ctx.strokeStyle = ctx.fillStyle = j ? "#ffe29c" : "#91ffda";
      ctx.beginPath();
      ctx.moveTo(cx, cy); ctx.lineTo(cx + dx * 20, cy + dy * 20); ctx.stroke();
      ctx.font = "bold 12px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(key, cx + dx * 30, cy + dy * 30 + 4);
      return key + " " + arrows[(Math.round(angle / (Math.PI / 4)) + 8) % 8];
    });
    caption.textContent = (text.length ? text.join("   ") : "Axes unset") + " · " + note +
      (i && data.simulation ? " · 50 mm grid" : "");
  }
}
