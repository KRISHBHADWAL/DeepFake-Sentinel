"use strict";

const $ = id => document.getElementById(id);
const summaries = [];
const percent = score => score == null ? "—" : (score * 100).toFixed(1) + "%";
const labels = {REAL: "Likely authentic", FAKE: "Possible manipulation", INCONCLUSIVE: "Inconclusive"};
const jpeg = data => "data:image/jpeg;base64," + data;
let selected, previewURL, result, report, timer, service;
let scanning = false;

function warning(message = "") {
  $("warning").hidden = !message;
  $("warning").textContent = message;
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}
function page() {
  stop();
  $("video").pause();
  const history = location.hash === "#history";
  $("history").hidden = !history;
  $("workspace").hidden = history || !!result;
  $("results").hidden = history || !result;
  $(history ? "historyTab" : "homeTab").setAttribute("aria-current", "page");
  $(history ? "homeTab" : "historyTab").removeAttribute("aria-current");
  if (history) renderHistory();
}
function renderHistory() {
  $("clear").disabled = !summaries.length;
  $("entries").textContent = summaries.length ? "" : "No scans yet.";
  for (const summary of summaries) {
    const row = document.createElement("div");
    row.className = "entry row";
    for (const [tag, text] of [["small", summary.time], ["span", summary.name],
      ["b", labels[summary.label]], ["small", percent(summary.score)]]) {
      const item = document.createElement(tag);
      item.textContent = text;
      row.append(item);
    }
    $("entries").append(row);
  }
}
$("clear").onclick = () => { summaries.length = 0; renderHistory(); };
window.addEventListener("hashchange", page);
page();

$("guide").onclick = $("helpBtn").onclick = () => $("help").showModal();
$("large").onclick = () => $("zoom").close();
$("expand").onclick = () => {
  stop();
  $("large").src = $("output").src;
  $("zoom").showModal();
};

async function statusCheck() {
  $("start").disabled = true;
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw Error();
    service = await response.json();
    $("compute").textContent = service.cuda_available ? service.gpu_name.replace(/ Laptop GPU$/, "") : "CPU";
    $("status").textContent = service.model_loaded ? "System online" : "Model unavailable";
    $("status").classList.toggle("ready", service.model_loaded);
    $("start").disabled = !service.model_loaded;
    warning(service.error);
  } catch {
    $("status").textContent = "Offline";
    $("compute").textContent = "Unavailable";
    warning("Cannot reach the local service. Start the server and refresh.");
  }
}
statusCheck();

function releasePreview() {
  $("video").pause();
  for (const tag of ["image", "video", "output", "large"]) $(tag).removeAttribute("src");
  $("video").load();
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  $("keys").replaceChildren();
  $("timeline").replaceChildren();
}
function reset() {
  if (scanning) return;
  releasePreview();
  selected = result = report = null;
  $("file").value = "";
  $("drop").hidden = $("art").hidden = false;
  $("selection").hidden = $("video").hidden = $("image").hidden = true;
  warning(service?.error);
  page();
  $("drop").focus();
}
$("newScan").onclick = $("reset").onclick = reset;

function choose(file) {
  if (!file || selected || scanning) return;
  const ext = file.name.split(".").pop().toLowerCase();
  if (!$("file").accept.split(",").includes("." + ext)) return warning("Unsupported format. See How it works for supported files.");
  if (!file.size || file.size > (service?.max_upload_bytes ?? 209715200)) return warning("Choose a nonempty file up to 200 MiB.");
  warning(service?.error);
  selected = file;
  $("filename").textContent = file.name;
  $("fileinfo").textContent = ext.toUpperCase() + " · " + (file.size / 1048576).toFixed(2) + " MiB";
  $("drop").hidden = $("art").hidden = true;
  $("selection").hidden = false;
  const target = $(["mp4","avi","mov","mkv","webm"].includes(ext) ? "video" : "image");
  target.src = previewURL = URL.createObjectURL(file);
  target.hidden = false;
  target.onerror = () => {
    if (!selected || scanning || result) return;
    target.hidden = true;
    $("art").hidden = false;
    $("progress").textContent = "Preview unavailable. You can still try a scan.";
  };
  $("progress").textContent = "";
  $("start").focus();
}
$("drop").onclick = () => $("file").click();
$("file").onchange = e => { choose(e.target.files[0]); e.target.value = ""; };
for (const name of ["dragover", "drop"]) window.addEventListener(name, e => e.preventDefault());
$("drop").ondragover = () => $("drop").classList.add("drag");
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = e => {
  $("drop").classList.remove("drag");
  choose(e.dataTransfer.files[0]);
};

$("start").onclick = async () => {
  if (scanning || !selected || !service?.model_loaded) return;
  warning();
  $("video").pause();
  scanning = $("reset").disabled = $("start").disabled = true;
  $("action").textContent = "Analyzing…";
  $("progress").textContent = "Detecting and scoring faces locally…";
  const body = new FormData();
  body.append("file", selected);
  try {
    const response = await fetch("/api/analyze", {method:"POST", body});
    const data = await response.json();
    if (!response.ok) throw Error(data.detail || "Scan failed.");
    result = data;
    const {annotated_frame, preview_frames, key_frames, ...metrics} = data;
    report = {file: selected.name, created: new Date().toISOString(), model: service.model,
      image_size: service.image_size, ...metrics};
    summaries.unshift({time:new Date().toLocaleTimeString(), name:selected.name,
      label:data.overall_label, score:data.overall_fake_probability});
    releasePreview();
    renderResult();
    page();
    if (!$("results").hidden) $("resultTitle").focus();
  } catch (error) {
    warning(error.message || "Unable to analyze this file.");
  } finally {
    scanning = $("reset").disabled = $("start").disabled = false;
    $("action").textContent = "Analyze file";
    $("progress").textContent = "";
  }
};

function renderResult() {
  const r = result;
  const video = r.media_type === "video";
  $("resultName").textContent = selected.name;
  $("results").style.setProperty("--tone", {REAL:"#57edbd", FAKE:"#ff9589", INCONCLUSIVE:"#ffcd81"}[r.overall_label]);
  $("verdict").textContent = labels[r.overall_label];
  $("reason").textContent = r.reason || "The score averages all face detections. Check the original source before drawing conclusions.";
  $("score").textContent = percent(r.overall_fake_probability);
  $("fill").style.width = (r.overall_fake_probability ?? 0) * 100 + "%";
  $("stats").textContent = video
    ? r.frames_with_faces + " of " + r.frames_analyzed + " sampled frames contain faces · " + r.total_faces_detected + " detections"
    : "Faces detected: " + r.total_faces;
  $("coverage").hidden = !r.coverage_warning;
  $("coverage").textContent = r.coverage_warning || "";
  $("controls").hidden = !video;
  if (video) {
    $("scrub").max = r.frames_analyzed - 1;
    $("peak").hidden = r.peak_sample == null;
    $("peak").onclick = () => { stop(); frame(r.peak_sample); };
    r.frames.forEach((sample, index) => {
      const bar = document.createElement("button");
      const score = sample.mean_score;
      bar.title = "Frame " + sample.frame_idx + " · " + (score == null ? "No faces" : percent(score));
      bar.setAttribute("aria-label", bar.title);
      bar.style.setProperty("--height", score == null ? "2px" : Math.max(6, score * 100) + "%");
      bar.style.setProperty("--color", score == null ? "#91a0b1" : score >= 0.5 ? "#ff9589" : "#57edbd");
      bar.tabIndex = -1; // The adjacent range input provides keyboard navigation.
      bar.onclick = () => { stop(); frame(index); };
      $("timeline").append(bar);
    });
    for (const key of r.key_frames) {
      const button = document.createElement("button");
      const image = new Image();
      image.src = jpeg(key.image);
      image.alt = "Show frame " + key.frame_idx;
      button.append(image);
      button.onclick = () => { stop(); frame(key.sample); };
      $("keys").append(button);
    }
  }
  frame(0);
}
function frame(i) {
  const video = result.media_type === "video";
  const sample = video ? result.frames[i] : result;
  $("output").src = jpeg(video ? result.preview_frames[i] : result.annotated_frame);
  $("scrub").value = i;
  $("counter").textContent = (i+1) + " / " + result.frames_analyzed;
  $("faces").replaceChildren();
  if (video) {
    $("timeline").querySelector("[aria-current]")?.removeAttribute("aria-current");
    $("timeline").children[i].setAttribute("aria-current", "true");
    $("sampleScore").textContent = "Frame mean " + percent(sample.mean_score) + " · Gray marks indicate no face";
    $("faces").textContent = "Frame " + sample.frame_idx + (sample.timestamp == null ? "" : " · " + sample.timestamp + " s")
      + (sample.faces.length ? "" : " · No faces");
  }
  for (const face of sample.faces) {
    const row = document.createElement("div");
    row.className = "row";
    row.textContent = "Face " + (face.face_id + 1);
    const score = document.createElement("span");
    score.textContent = percent(face.fake_probability) + " · " + labels[face.label];
    row.append(score);
    $("faces").append(row);
  }
}
$("scrub").oninput = e => { stop(); frame(+e.target.value); };
$("play").onclick = () => {
  if (timer) return stop();
  $("play").textContent = "Pause";
  timer = setInterval(() => frame((+$("scrub").value + 1) % result.frames_analyzed), 280);
};
$("export").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type:"application/json"}));
  link.download = selected.name + ".sentinel.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
