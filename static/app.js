const $ = id => document.getElementById(id);
const err = msg => { $("alertBox").textContent = msg; $("alertBox").classList.toggle("d-none", !msg); };
const stat = (id, txt) => { $(id).textContent = txt; $(id).classList.remove("d-none"); };

function draw(cvs, el, faces) {
  cvs.width = el.clientWidth; cvs.height = el.clientHeight;
  const ctx = cvs.getContext("2d"), sx = cvs.width / (el.naturalWidth || el.videoWidth), sy = cvs.height / (el.naturalHeight || el.videoHeight);
  ctx.clearRect(0, 0, cvs.width, cvs.height);
  faces.forEach(f => {
    const [x, y, w, h] = f.box, txt = f.distance !== null ? `${f.name} (${f.distance})` : f.name;
    ctx.strokeStyle = f.name !== "Unknown" ? "#198754" : "#dc3545"; ctx.lineWidth = 2.5;
    ctx.strokeRect(x * sx, y * sy, w * sx, h * sy);
    ctx.fillStyle = ctx.strokeStyle; ctx.fillRect(x * sx, y * sy - 22, ctx.measureText(txt).width + 12, 22);
    ctx.fillStyle = "#fff"; ctx.font = "13px sans-serif"; ctx.fillText(txt, x * sx + 6, y * sy - 6);
  });
}

// 1. Image
$("imgInput").onchange = async e => {
  err(""); const f = e.target.files[0]; if (!f) return;
  $("imgView").src = URL.createObjectURL(f);
  const fd = new FormData(); fd.append("file", f);
  try {
    const d = await (await fetch("/predict-image", { method: "POST", body: fd })).json();
    if (d.error) return err(d.error);
    if (!d.faces.length) err("No face found.");
    stat("imgStat", `${d.latency_ms} ms • ${d.fps} FPS`);
    $("imgView").onload = () => draw($("imgCvs"), $("imgView"), d.faces);
  } catch { err("Server not running."); }
};

// 2. Video
let timeline = [];
$("vidBtn").onclick = async () => {
  err(""); const f = $("vidInput").files[0]; if (!f) return err("Select a video.");
  $("vidView").src = URL.createObjectURL(f); stat("vidStat", "Processing...");
  const fd = new FormData(); fd.append("file", f); fd.append("skip", $("vidSkip").value);
  try {
    const d = await (await fetch("/predict-video", { method: "POST", body: fd })).json();
    timeline = d.timeline; stat("vidStat", `${d.total_frames} frames • ${d.fps} FPS`);
    $("vidView").play();
  } catch { err("Video failed."); }
};
$("vidView").ontimeupdate = () => {
  const v = $("vidView"); if (!timeline.length || !v.duration) return;
  draw($("vidCvs"), v, timeline[Math.min(timeline.length - 1, Math.floor((v.currentTime / v.duration) * timeline.length))].faces);
};

// 3. Webcam
let camOn = false, stream = null, n = 0, last = [], busy = false;
$("camStart").onclick = async () => {
  err(""); if (camOn) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    const v = $("camView"), off = document.createElement("canvas"); v.srcObject = stream; camOn = true;
    const loop = () => {
      if (!camOn) return;
      if (v.videoWidth) {
        draw($("camCvs"), v, last);
        if (!busy && ++n % Math.max(1, +$("camSkip").value) === 0) {
          busy = true; off.width = v.videoWidth; off.height = v.videoHeight; off.getContext("2d").drawImage(v, 0, 0);
          off.toBlob(async b => {
            const fd = new FormData(); fd.append("file", b, "f.jpg");
            try {
              const d = await (await fetch("/predict-frame", { method: "POST", body: fd })).json();
              last = d.faces || []; stat("camStat", `${d.latency_ms} ms • ${d.fps} FPS`);
            } catch { err("Server lost."); }
            busy = false;
          }, "image/jpeg", 0.8);
        }
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  } catch { err("Camera blocked or missing."); }
};
$("camStop").onclick = () => { camOn = false; stream?.getTracks().forEach(t => t.stop()); };

// 4. Enrol & Gallery
async function loadGal() {
  const d = await (await fetch("/gallery")).json();
  $("galList").innerHTML = Object.entries(d.gallery).map(([k, v]) => `<li><span>${k}</span><span class="badge">${v} photo(s)</span></li>`).join("");
}

$("enrBtn").onclick = async () => {
  err(""); const name = $("pName").value, f = $("pFile").files[0];
  if (!name || !f) return err("Enter name and photo.");
  const fd = new FormData(); fd.append("name", name); fd.append("file", f);
  const d = await (await fetch("/enroll", { method: "POST", body: fd })).json();
  if (d.error) return err(d.error);
  $("pName").value = ""; loadGal();
};
loadGal();

