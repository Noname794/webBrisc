"use strict";

const byId = (id) => document.getElementById(id);
const original = byId("original");
const mask = byId("mask");
const gtMask = byId("gt-mask");
const entropyMap = byId("entropy-map");
const upload = byId("upload");
const maskUpload = byId("mask-upload");
const pickMask = byId("pick-mask");
const clearMask = byId("clear-mask");
const maskMatch = byId("mask-match");
const maskMatchText = byId("mask-match-text");
const toggleGt = byId("toggle-gt");
const gtBar = byId("gt-bar");
const dropZone = byId("drop-zone");
const predict = byId("predict");
const download = byId("download");
const entropyDownload = byId("download-entropy");
const modes = document.querySelectorAll("[data-mode]");
const counts = document.querySelectorAll("[data-label]");
const sampleUrl = original.src;
const number = new Intl.NumberFormat("vi-VN");
const scoreNumber = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const entropyNumber = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 4 });
const percent = new Intl.NumberFormat("vi-VN", { style: "percent", maximumFractionDigits: 2 });

let file = null;
let manualMaskFile = null;
let autoMaskInfo = null;
let objectUrl = null;
let busy = false;
let ready = false;
let hasResult = false;
let hasGtResult = false;
let lookupSeq = 0;

function updateGtVisibility() {
  const mode = byId("scan").dataset.view;
  const showOverlayModes = mode === "overlay" || mode === "mask";
  gtBar.hidden = !(hasGtResult && showOverlayModes);
  gtMask.hidden = !(hasGtResult && showOverlayModes && toggleGt.checked);
}

function showMode(mode) {
  byId("scan").dataset.view = mode;
  const showEntropy = mode === "entropy";
  entropyMap.hidden = !showEntropy;
  byId("entropy-key").hidden = !showEntropy;
  byId("entropy-result").hidden = !showEntropy;
  byId("mask-result").hidden = showEntropy;
  byId("eval-result").hidden = showEntropy || !hasGtResult;
  for (const button of modes) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  updateGtVisibility();
}

function renderMaskMatch() {
  if (manualMaskFile) {
    maskMatch.classList.add("matched");
    maskMatchText.textContent = "Mask chuẩn thủ công: " + manualMaskFile.name;
    maskMatchText.title = manualMaskFile.name;
    pickMask.textContent = "Đổi mask";
    clearMask.hidden = false;
    return;
  }
  clearMask.hidden = true;
  if (autoMaskInfo && autoMaskInfo.found) {
    maskMatch.classList.add("matched");
    maskMatchText.textContent = "Tự động khớp mask: " + autoMaskInfo.name;
    maskMatchText.title = autoMaskInfo.name;
    pickMask.textContent = "Đổi mask";
  } else {
    maskMatch.classList.remove("matched");
    maskMatchText.textContent = "Chưa có mask chuẩn tự động";
    maskMatchText.title = "";
    pickMask.textContent = "Chọn mask";
  }
}

async function lookupAutoMask(nextFile) {
  const seq = ++lookupSeq;
  autoMaskInfo = null;
  maskMatch.classList.remove("matched");
  maskMatchText.textContent = "Đang tìm mask chuẩn tự động…";
  clearMask.hidden = true;
  try {
    const query = nextFile
      ? "/lookup-mask?name=" + encodeURIComponent(nextFile.name)
      : "/lookup-mask?sample=1";
    const response = await fetch(query);
    if (!response.ok) throw new Error("lookup failed");
    const info = await response.json();
    if (seq !== lookupSeq) return;
    autoMaskInfo = info;
  } catch (_err) {
    if (seq !== lookupSeq) return;
    autoMaskInfo = { found: false };
  }
  renderMaskMatch();
}

function updateControls() {
  upload.disabled = busy;
  maskUpload.disabled = busy;
  pickMask.disabled = busy;
  clearMask.disabled = busy;
  predict.disabled = busy || !ready;
  byId("use-sample").disabled = busy;
  byId("use-sample").hidden = !file;
  byId("sample-note").hidden = Boolean(file);
  for (const button of modes) {
    button.disabled = button.dataset.mode !== "original" && !hasResult;
  }
}

function clearResult() {
  hasResult = false;
  hasGtResult = false;
  showMode("original");
  mask.hidden = true;
  mask.removeAttribute("src");
  gtMask.hidden = true;
  gtMask.removeAttribute("src");
  gtBar.hidden = true;
  entropyMap.removeAttribute("src");
  entropyDownload.removeAttribute("href");
  byId("entropy-sunc").textContent = "";
  byId("entropy-mean").textContent = "";
  byId("entropy-max").textContent = "";
  byId("entropy-grid").textContent = "";
  byId("eval-result").hidden = true;
  byId("metric-iou").textContent = "—";
  byId("metric-iou-pct").textContent = "";
  byId("metric-dice").textContent = "—";
  byId("metric-dice-pct").textContent = "";
  byId("metric-pr").textContent = "—";
  byId("metric-tp-gt").textContent = "—";
  byId("eval-class").textContent = "";
  byId("gt-legend-row").hidden = true;
  byId("gt-pixels").textContent = "—";
  byId("eval-missing").hidden = true;
  byId("eval-missing").textContent = "";
  download.hidden = true;
  download.removeAttribute("href");
  for (const row of counts) row.textContent = "—";
  byId("summary").textContent = "Chưa có kết quả phân đoạn.";
  byId("status").textContent = "";
}

async function selectImage(nextFile) {
  if (busy) return;
  byId("error").textContent = "";
  if (nextFile && nextFile.size > 10 * 1024 * 1024) {
    byId("error").textContent = "Ảnh vượt quá dung lượng 10 MB.";
    return;
  }
  if (nextFile && !["image/jpeg", "image/png"].includes(nextFile.type)
      && (nextFile.type || !/\.(jpe?g|png)$/i.test(nextFile.name))) {
    byId("error").textContent = "Chọn ảnh JPG hoặc PNG.";
    return;
  }
  busy = true;
  updateControls();
  const nextUrl = nextFile ? URL.createObjectURL(nextFile) : sampleUrl;
  try {
    const preview = new Image();
    preview.src = nextUrl;
    await preview.decode();
    const w = preview.naturalWidth;
    const h = preview.naturalHeight;
    if (Math.max(w, h) > 4096 || w * h > 8000000) {
      throw new RangeError("Ảnh vượt quá 8 triệu pixel hoặc có cạnh dài hơn 4096 px.");
    }
    clearResult();
    manualMaskFile = null;
    original.src = nextUrl;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = nextFile ? nextUrl : null;
    file = nextFile;
    ready = true;
    byId("file-name").textContent = file ? file.name : "mri-mau.jpg";
    byId("dimensions").textContent = w + " × " + h + " px";
    lookupAutoMask(file);
  } catch (error) {
    if (nextFile) URL.revokeObjectURL(nextUrl);
    byId("error").textContent = error instanceof RangeError
      ? error.message : "Không đọc được ảnh. Hãy chọn lại tệp JPG hoặc PNG.";
  } finally {
    busy = false;
    updateControls();
  }
}

function selectManualMask(chosen) {
  if (busy || !chosen) return;
  byId("error").textContent = "";
  if (chosen.size > 10 * 1024 * 1024) {
    byId("error").textContent = "Tệp mask chuẩn vượt quá dung lượng 10 MB.";
    return;
  }
  if (!["image/jpeg", "image/png"].includes(chosen.type)
      && (chosen.type || !/\.(jpe?g|png)$/i.test(chosen.name))) {
    byId("error").textContent = "Tệp mask chuẩn phải có định dạng PNG hoặc JPG.";
    return;
  }
  manualMaskFile = chosen;
  renderMaskMatch();
  if (hasResult) {
    byId("status").textContent = "Đã cập nhật mask chuẩn. Bấm «Chạy phân đoạn» để tính lại chỉ số.";
  }
}

function showResult(result) {
  const url = "data:image/png;base64," + result.mask;
  mask.src = url;
  mask.hidden = false;
  hasResult = true;
  for (const row of counts) {
    row.textContent = number.format(result.counts[Number(row.dataset.label)]);
  }
  const pixels = result.width * result.height;
  const tumorPixels = pixels - result.counts[0];
  byId("summary").textContent = tumorPixels
    ? "Vùng u dự đoán chiếm " + percent.format(tumorPixels / pixels) + " diện tích lát cắt."
    : "Mô hình không đánh dấu vùng u trên lát cắt này.";
  download.href = url;
  const stem = byId("file-name").textContent.replace(/\.[^.]+$/, "");
  download.download = stem + "_mask.png";
  download.hidden = false;

  const gt = result.ground_truth;
  if (gt && gt.found && gt.metrics) {
    hasGtResult = true;
    toggleGt.checked = true;
    gtMask.src = "data:image/png;base64," + gt.png;
    const m = gt.metrics;
    byId("eval-class").textContent = m.class_name;
    byId("metric-iou").textContent = scoreNumber.format(m.iou);
    byId("metric-iou-pct").textContent = percent.format(m.iou);
    byId("metric-dice").textContent = scoreNumber.format(m.dice);
    byId("metric-dice-pct").textContent = percent.format(m.dice);
    byId("metric-pr").textContent = scoreNumber.format(m.precision) + " / " + scoreNumber.format(m.recall);
    byId("metric-tp-gt").textContent = number.format(m.tp) + " / " + number.format(m.gt_pixels) + " px";
    byId("gt-pixels").textContent = number.format(m.gt_pixels);
    byId("gt-legend-row").hidden = false;
    byId("eval-missing").hidden = true;
  } else {
    hasGtResult = false;
    gtMask.removeAttribute("src");
    gtMask.hidden = true;
    byId("gt-legend-row").hidden = true;
    byId("eval-missing").textContent = "Chưa tìm thấy mask chuẩn tự động cho ảnh này. Bạn có thể bấm «Chọn mask» ở trên để tính IoU và Dice.";
    byId("eval-missing").hidden = false;
  }

  const entropy = result.entropy;
  const entropyUrl = "data:image/png;base64," + entropy.png;
  entropyMap.src = entropyUrl;
  entropyDownload.href = entropyUrl;
  entropyDownload.download = stem + "_entropy.png";
  byId("entropy-sunc").textContent = entropyNumber.format(entropy.s_unc);
  byId("entropy-mean").textContent = entropyNumber.format(entropy.mean);
  byId("entropy-max").textContent = entropyNumber.format(entropy.max);
  const [height, width] = entropy.grid;
  byId("entropy-grid").textContent = "Tính trên lưới dự đoán " + width + " × " + height + " pixel.";
  showMode("overlay");
}

async function runPrediction() {
  if (busy || !ready) return;
  busy = true;
  clearResult();
  updateControls();
  byId("error").textContent = "";
  predict.textContent = "Đang phân đoạn…";
  predict.classList.add("running");
  const foldCount = Number(predict.dataset.folds) || 5;
  byId("status").textContent = "Đang xử lý ảnh với " + foldCount + " fold, vui lòng chờ…";
  const data = new FormData();
  if (file) data.append("image", file);
  else data.append("sample", "1");
  if (manualMaskFile) data.append("mask", manualMaskFile);
  try {
    const response = await fetch("/predict", { method: "POST", body: data });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Phân đoạn thất bại.");
    showResult(result);
    const hasGt = Boolean(result.ground_truth && result.ground_truth.found);
    const runInfo = [
      result.folds ? result.folds + " fold" : "",
      result.device || "",
      hasGt ? "Đã phủ mask chuẩn" : "",
    ].filter(Boolean).join(" · ");
    const doneText = hasGt
      ? "Đã có mặt nạ, chỉ số và entropy"
      : "Đã có mặt nạ và bản đồ entropy";
    byId("status").textContent = runInfo ? doneText + " (" + runInfo + ")." : doneText + ".";
  } catch (error) {
    byId("status").textContent = "";
    byId("error").textContent = error instanceof TypeError || error instanceof SyntaxError
      ? "Mất kết nối với máy chủ. Hãy chạy lại phân đoạn." : error.message;
  } finally {
    busy = false;
    predict.textContent = "Chạy phân đoạn";
    predict.classList.remove("running");
    updateControls();
  }
}

upload.addEventListener("change", () => {
  const chosen = upload.files[0];
  upload.value = "";
  if (chosen) selectImage(chosen);
});
pickMask.addEventListener("click", () => {
  if (!busy) maskUpload.click();
});
maskUpload.addEventListener("change", () => {
  const chosen = maskUpload.files[0];
  maskUpload.value = "";
  if (chosen) selectManualMask(chosen);
});
clearMask.addEventListener("click", () => {
  if (busy) return;
  manualMaskFile = null;
  renderMaskMatch();
  if (hasResult) {
    byId("status").textContent = "Đã chuyển về tìm mask tự động. Bấm «Chạy phân đoạn» để tính lại chỉ số.";
  }
});
toggleGt.addEventListener("change", updateGtVisibility);
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropZone.classList.add("over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("over"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("over");
  if (busy) return;
  if (event.dataTransfer.files.length === 1) selectImage(event.dataTransfer.files[0]);
  else byId("error").textContent = "Chọn một ảnh cho mỗi lần phân đoạn.";
});
for (const button of modes) {
  button.addEventListener("click", () => showMode(button.dataset.mode));
}
predict.addEventListener("click", runPrediction);
byId("use-sample").addEventListener("click", () => selectImage(null));
selectImage(null);
