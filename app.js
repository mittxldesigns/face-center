// Face Center — face-aware square crop with cover-fit zoom.
// Algorithm ported from the Python OpenCV version we already shipped:
//   1. Detect face (largest if multiple).
//   2. Compute scale = max(cover-fit, face-fraction-fill).
//   3. Position face_cx at canvas horizontal center; eye-line at 45% from top.
//   4. Clamp offsets so the canvas is always 100% covered (no padding ever).

import {
  FaceDetector,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ----- DOM refs -----
const $ = (id) => document.getElementById(id);
const dropZone = $("dropZone");
const fileInput = $("fileInput");
const status = $("status");
const statusText = $("statusText");
const statusCounter = $("statusCounter");
const progressBar = $("progressBar");
const results = $("results");
const resultsTitle = $("resultsTitle");
const resultsSummary = $("resultsSummary");
const grid = $("grid");
const errorsBox = $("errors");
const errorList = $("errorList");
const downloadBtn = $("downloadBtn");
const resetBtn = $("resetBtn");

const sizeInput = $("size");
const sizeOut = $("sizeOut");
const faceFracInput = $("faceFrac");
const faceFracOut = $("faceFracOut");
const eyeYInput = $("eyeY");
const eyeYOut = $("eyeYOut");
const formatSelect = $("format");
const qualityInput = $("quality");
const qualityOut = $("qualityOut");
const settingsMeta = $("settingsMeta");

// ----- Settings state -----
const settings = {
  outputSize: 1200,
  faceFraction: 0.42,
  eyeLineY: 0.45,
  eyeLineFromFaceTop: 0.40,
  outputFormat: "original",
  quality: 0.92,
};

function bindRange(input, output, key, transform = (v) => +v) {
  input.addEventListener("input", () => {
    const v = transform(input.value);
    settings[key] = v;
    output.textContent = key === "quality" ? Math.round(v * 100) : v;
    updateSettingsMeta();
  });
}
bindRange(sizeInput, sizeOut, "outputSize", (v) => parseInt(v, 10));
bindRange(faceFracInput, faceFracOut, "faceFraction");
bindRange(eyeYInput, eyeYOut, "eyeLineY");
qualityInput.addEventListener("input", () => {
  settings.quality = qualityInput.value / 100;
  qualityOut.textContent = qualityInput.value;
  updateSettingsMeta();
});
formatSelect.addEventListener("change", () => {
  settings.outputFormat = formatSelect.value;
  updateSettingsMeta();
});

function updateSettingsMeta() {
  const fmt =
    settings.outputFormat === "original"
      ? "original format"
      : settings.outputFormat.replace("image/", "").toUpperCase();
  settingsMeta.textContent = `${settings.outputSize}×${settings.outputSize} · face ${Math.round(
    settings.faceFraction * 100
  )}% · ${fmt}`;
}
updateSettingsMeta();

// ----- MediaPipe init (lazy, but warm-up on page load) -----
let faceDetectorPromise = null;

async function getFaceDetector() {
  if (!faceDetectorPromise) {
    faceDetectorPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      return await FaceDetector.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
          delegate: "GPU",
        },
        runningMode: "IMAGE",
        minDetectionConfidence: 0.4,
      });
    })();
  }
  return faceDetectorPromise;
}
getFaceDetector().catch((e) => console.warn("Face detector preload failed:", e));

// ----- Image utilities -----
const SUPPORTED_EXTS = new Set([
  "jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff", "heic", "heif",
]);

function getExt(name) {
  const i = name.lastIndexOf(".");
  return i >= 0 ? name.slice(i + 1).toLowerCase() : "";
}

function isImageFile(name, mimeType) {
  const ext = getExt(name);
  if (SUPPORTED_EXTS.has(ext)) return true;
  if (mimeType && mimeType.startsWith("image/")) return true;
  return false;
}

let utifLoaded = false;
async function ensureUTIF() {
  if (utifLoaded) return;
  await loadScript("https://cdn.jsdelivr.net/npm/utif@3.1.0/UTIF.js");
  utifLoaded = true;
}
let heic2anyLoaded = false;
async function ensureHeic2Any() {
  if (heic2anyLoaded) return;
  await loadScript("https://cdn.jsdelivr.net/npm/heic2any@0.0.4/dist/heic2any.min.js");
  heic2anyLoaded = true;
}
function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("script load failed: " + src));
    document.head.appendChild(s);
  });
}

async function decodeToImageElement(file) {
  const ext = getExt(file.name);

  if (ext === "tif" || ext === "tiff") {
    await ensureUTIF();
    const buf = await file.arrayBuffer();
    const ifds = window.UTIF.decode(buf);
    if (!ifds.length) throw new Error("TIFF decode failed");
    window.UTIF.decodeImage(buf, ifds[0]);
    const rgba = window.UTIF.toRGBA8(ifds[0]);
    const w = ifds[0].width, h = ifds[0].height;
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d");
    const imgData = ctx.createImageData(w, h);
    imgData.data.set(rgba);
    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  if (ext === "heic" || ext === "heif" || file.type === "image/heic" || file.type === "image/heif") {
    await ensureHeic2Any();
    const jpegBlob = await window.heic2any({ blob: file, toType: "image/jpeg", quality: 0.95 });
    const blob = Array.isArray(jpegBlob) ? jpegBlob[0] : jpegBlob;
    return await blobToImage(blob);
  }

  return await blobToImage(file);
}

function blobToImage(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("image decode failed"));
    };
    img.src = url;
  });
}

// ----- Core algorithm -----
async function processOne(file) {
  const detector = await getFaceDetector();
  let imgEl;
  try {
    imgEl = await decodeToImageElement(file);
  } catch (e) {
    return { ok: false, name: file.name, reason: e.message || "decode failed" };
  }

  const iw = imgEl.naturalWidth || imgEl.width;
  const ih = imgEl.naturalHeight || imgEl.height;
  if (!iw || !ih) {
    return { ok: false, name: file.name, reason: "image has zero dimension" };
  }

  let face = null;
  try {
    const result = detector.detect(imgEl);
    if (result && result.detections && result.detections.length > 0) {
      face = result.detections.reduce((a, b) => {
        const aa = a.boundingBox.width * a.boundingBox.height;
        const bb = b.boundingBox.width * b.boundingBox.height;
        return aa >= bb ? a : b;
      });
    }
  } catch (e) {
    console.warn("face detect threw:", e);
  }

  let face_cx, eye_cy, face_h;
  if (face) {
    const bb = face.boundingBox;
    face_cx = bb.originX + bb.width / 2;
    eye_cy = bb.originY + bb.height * settings.eyeLineFromFaceTop;
    face_h = bb.height;
  } else {
    face_cx = iw / 2;
    eye_cy = ih * 0.40;
    face_h = Math.min(iw, ih) * 0.30;
  }

  const side = settings.outputSize;
  const coverScale = Math.max(side / iw, side / ih);
  const faceScale = (side * settings.faceFraction) / face_h;
  const scale = Math.max(coverScale, faceScale);
  const newW = Math.max(side, Math.round(iw * scale));
  const newH = Math.max(side, Math.round(ih * scale));

  const targetX = side / 2;
  const targetY = side * settings.eyeLineY;
  const sfx = face_cx * scale;
  const sfy = eye_cy * scale;
  let xOffset = targetX - sfx;
  let yOffset = targetY - sfy;
  xOffset = Math.max(side - newW, Math.min(0, xOffset));
  yOffset = Math.max(side - newH, Math.min(0, yOffset));

  const canvas = document.createElement("canvas");
  canvas.width = side;
  canvas.height = side;
  const ctx = canvas.getContext("2d", { alpha: false });
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, side, side);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(imgEl, xOffset, yOffset, newW, newH);

  let mime, outExt;
  if (settings.outputFormat === "original") {
    const inExt = getExt(file.name);
    if (inExt === "png" || inExt === "gif" || inExt === "bmp" || inExt === "tif" || inExt === "tiff") {
      mime = "image/png"; outExt = "png";
    } else if (inExt === "webp") {
      mime = "image/webp"; outExt = "webp";
    } else if (inExt === "heic" || inExt === "heif") {
      mime = "image/jpeg"; outExt = "jpg";
    } else {
      mime = "image/jpeg"; outExt = "jpg";
    }
  } else {
    mime = settings.outputFormat;
    outExt = mime === "image/png" ? "png" : mime === "image/webp" ? "webp" : "jpg";
  }

  const blob = await new Promise((resolve) => {
    if (mime === "image/png") {
      canvas.toBlob(resolve, mime);
    } else {
      canvas.toBlob(resolve, mime, settings.quality);
    }
  });
  if (!blob) {
    return { ok: false, name: file.name, reason: `encode to ${mime} failed` };
  }

  const baseName = file.name.replace(/\.[^.]+$/, "");
  const outName = `${baseName}.${outExt}`;
  return { ok: true, name: outName, blob, faceDetected: !!face };
}

// ----- ZIP handling -----
async function expandZip(file) {
  const zip = await window.JSZip.loadAsync(file);
  const out = [];
  const entries = Object.values(zip.files);
  for (const entry of entries) {
    if (entry.dir) continue;
    if (entry.name.includes("__MACOSX") || entry.name.startsWith(".")) continue;
    const ext = getExt(entry.name);
    if (!SUPPORTED_EXTS.has(ext)) continue;
    const blob = await entry.async("blob");
    const baseName = entry.name.split("/").pop();
    out.push(new File([blob], baseName, { type: blob.type }));
  }
  return out;
}

async function expandFiles(files) {
  const out = [];
  const errors = [];
  for (const f of files) {
    const ext = getExt(f.name);
    if (ext === "zip") {
      try {
        const inner = await expandZip(f);
        out.push(...inner);
        if (inner.length === 0) errors.push({ name: f.name, reason: "ZIP contained no images" });
      } catch (e) {
        errors.push({ name: f.name, reason: "ZIP read failed: " + e.message });
      }
    } else if (isImageFile(f.name, f.type)) {
      out.push(f);
    } else {
      errors.push({ name: f.name, reason: "unsupported file type" });
    }
  }
  return { files: out, errors };
}

// ----- Safe DOM helpers (no innerHTML anywhere) -----
function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2).toLowerCase(), v);
    else node.setAttribute(k, v);
  }
  for (const c of children) {
    if (c == null) continue;
    node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
  }
  return node;
}

function clearChildren(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

// ----- Main flow -----
let currentResults = [];
let currentErrors = [];

async function handleFiles(fileList) {
  const all = Array.from(fileList);
  if (all.length === 0) return;

  currentResults = [];
  currentErrors = [];
  results.classList.add("hidden");
  errorsBox.classList.add("hidden");
  clearChildren(errorList);
  clearChildren(grid);
  downloadBtn.disabled = true;

  status.classList.remove("hidden");
  statusText.textContent = "Reading files…";
  progressBar.style.width = "0%";
  statusCounter.textContent = "";

  const { files, errors: expandErrors } = await expandFiles(all);
  currentErrors.push(...expandErrors);

  if (files.length === 0) {
    statusText.textContent = "No images found.";
    finalize();
    return;
  }

  statusText.textContent = "Loading face model…";
  try {
    await getFaceDetector();
  } catch (e) {
    statusText.textContent = "Face model failed to load. Check your connection.";
    return;
  }

  results.classList.remove("hidden");
  resultsTitle.textContent = "Processing…";
  resultsSummary.textContent = `${files.length} ${files.length === 1 ? "image" : "images"}`;

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    statusText.textContent = `Processing ${file.name}`;
    statusCounter.textContent = `${i + 1} / ${files.length}`;
    progressBar.style.width = ((i / files.length) * 100).toFixed(1) + "%";
    await new Promise((r) => requestAnimationFrame(r));

    const res = await processOne(file);
    if (res.ok) {
      currentResults.push(res);
      addThumb(res);
    } else {
      currentErrors.push({ name: file.name, reason: res.reason });
    }
  }

  progressBar.style.width = "100%";
  finalize();
}

function addThumb(res) {
  const url = URL.createObjectURL(res.blob);
  const img = el("img", { src: url, alt: res.name, loading: "lazy" });
  const badge = el("div", {
    class: "badge " + (res.faceDetected ? "success" : "warn"),
    text: res.faceDetected ? "face ✓" : "centered",
  });
  const name = el("div", { class: "name", text: res.name });
  const thumb = el("div", { class: "thumb" }, [img, badge, name]);
  grid.appendChild(thumb);
}

function finalize() {
  status.classList.add("hidden");

  const total = currentResults.length;
  const detected = currentResults.filter((r) => r.faceDetected).length;
  if (total > 0) {
    results.classList.remove("hidden");
    resultsTitle.textContent = `Done — ${total} ${total === 1 ? "image" : "images"}`;
    const detail =
      detected === total
        ? "all face-detected"
        : `${detected} face-detected, ${total - detected} fell back to center crop`;
    resultsSummary.textContent = detail;
    downloadBtn.disabled = false;
  }

  if (currentErrors.length > 0) {
    errorsBox.classList.remove("hidden");
    clearChildren(errorList);
    for (const e of currentErrors) {
      const li = el("li", {}, [
        el("strong", { text: e.name }),
        document.createTextNode(" — " + e.reason),
      ]);
      errorList.appendChild(li);
    }
  }
}

// ----- ZIP download -----
async function downloadAsZip() {
  if (currentResults.length === 0) return;
  downloadBtn.disabled = true;
  downloadBtn.textContent = "Building ZIP…";

  try {
    const zip = new window.JSZip();
    const seen = new Map();
    for (const r of currentResults) {
      let name = r.name;
      const count = seen.get(name) || 0;
      if (count > 0) {
        const dot = name.lastIndexOf(".");
        const stem = dot > 0 ? name.slice(0, dot) : name;
        const ext = dot > 0 ? name.slice(dot) : "";
        name = `${stem}-${count}${ext}`;
      }
      seen.set(r.name, count + 1);
      zip.file(name, r.blob);
    }
    const blob = await zip.generateAsync({
      type: "blob",
      compression: "DEFLATE",
      compressionOptions: { level: 6 },
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const stamp = new Date().toISOString().slice(0, 10);
    a.download = `face-centered-${stamp}.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } finally {
    downloadBtn.disabled = false;
    downloadBtn.textContent = "Download ZIP";
  }
}

// ----- Event wiring -----
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length) {
    handleFiles(fileInput.files);
    fileInput.value = "";
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  if (e.dataTransfer && e.dataTransfer.files.length) {
    handleFiles(e.dataTransfer.files);
  }
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer && e.dataTransfer.files.length) {
    handleFiles(e.dataTransfer.files);
  }
});

downloadBtn.addEventListener("click", downloadAsZip);
resetBtn.addEventListener("click", () => {
  currentResults = [];
  currentErrors = [];
  results.classList.add("hidden");
  errorsBox.classList.add("hidden");
  clearChildren(grid);
  clearChildren(errorList);
  status.classList.add("hidden");
  dropZone.scrollIntoView({ behavior: "smooth", block: "center" });
});
