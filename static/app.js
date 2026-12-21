(() => {
  const MAX_SEND_WIDTH = 640;
  const FRAME_INTERVAL_MS = 120;
  const TRACK_WINDOW = 3;
  const TRACK_TTL_MS = 750;
  const TRACK_IOU_THRESHOLD = 0.3;

  const ui = {
    subtitle: document.getElementById("model-subtitle"),
    stateBox: document.getElementById("system-state"),
    stateLabel: document.getElementById("state-label"),
    stage: document.getElementById("stage-frame"),
    video: document.getElementById("camera-video"),
    photo: document.getElementById("photo-preview"),
    canvas: document.getElementById("overlay-canvas"),
    stageMessage: document.getElementById("stage-message"),
    stageTitle: document.getElementById("stage-title"),
    stageDesc: document.getElementById("stage-desc"),
    errorBanner: document.getElementById("error-banner"),
    errorText: document.getElementById("error-text"),
    btnCamera: document.getElementById("btn-camera"),
    btnCameraLabel: document.getElementById("btn-camera-label"),
    btnMirror: document.getElementById("btn-mirror"),
    photoInput: document.getElementById("photo-input"),
    btnClearPhoto: document.getElementById("btn-clear-photo"),
    telemetry: document.getElementById("telemetry"),
    faceCount: document.getElementById("face-count"),
    resultsBody: document.getElementById("results-body"),
    thresholdRange: document.getElementById("threshold-range"),
    thresholdValue: document.getElementById("threshold-value"),
    thresholdHint: document.getElementById("threshold-hint"),
    minScoreRange: document.getElementById("min-score-range"),
    minScoreValue: document.getElementById("min-score-value"),
    smoothToggle: document.getElementById("smooth-toggle"),
    classTotal: document.getElementById("class-total"),
    classList: document.getElementById("class-list"),
  };

  const ctx = ui.canvas.getContext("2d");
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  const state = {
    mode: "idle",
    stream: null,
    mirror: true,
    timerId: null,
    inFlight: false,
    abortController: null,
    photoObjectUrl: null,
    photoFile: null,
    unknownLabel: "Tidak dikenali",
    lastRawFaces: [],
    lastDisplayedFaces: [],
    lastMeta: null,
    tracks: [],
    nextTrackId: 1,
    infoLoaded: false,
  };

  function setStatus(kind, label) {
    ui.stateBox.dataset.state = kind;
    ui.stateLabel.textContent = label;
  }

  function showError(message) {
    ui.errorText.textContent = message;
    ui.errorBanner.hidden = false;
  }

  function clearError() {
    ui.errorBanner.hidden = true;
    ui.errorText.textContent = "";
  }

  function showStageMessage(title, desc) {
    ui.stageTitle.textContent = title;
    ui.stageDesc.textContent = desc;
    ui.stageMessage.hidden = false;
  }

  function hideStageMessage() {
    ui.stageMessage.hidden = true;
  }

  function getThreshold() {
    return parseFloat(ui.thresholdRange.value);
  }

  function getMinScore() {
    return parseFloat(ui.minScoreRange.value);
  }

  function syncMirrorUI() {
    ui.video.classList.toggle("mirrored", state.mirror);
    ui.btnMirror.setAttribute("aria-pressed", String(state.mirror));
    ui.btnMirror.querySelector("span").textContent = state.mirror ? "Cermin: Aktif" : "Cermin: Mati";
    drawOverlay();
  }

  function clearTracks() {
    state.tracks = [];
  }

  function computeIoU(a, b) {
    const ax2 = a.x + a.w;
    const ay2 = a.y + a.h;
    const bx2 = b.x + b.w;
    const by2 = b.y + b.h;
    const ix1 = Math.max(a.x, b.x);
    const iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(ax2, bx2);
    const iy2 = Math.min(ay2, by2);
    const iw = Math.max(0, ix2 - ix1);
    const ih = Math.max(0, iy2 - iy1);
    const inter = iw * ih;
    if (inter <= 0) return 0;
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  function classifyWithThreshold(nearest, sim, threshold) {
    const recognized = sim >= threshold;
    return {
      recognized,
      label: recognized ? nearest : state.unknownLabel,
    };
  }

  function smoothFaces(rawFaces) {
    const threshold = getThreshold();
    if (!ui.smoothToggle.checked || state.mode !== "camera") {
      return rawFaces.map((face) => {
        const cls = classifyWithThreshold(face.nearest, face.sim, threshold);
        return { ...face, ...cls };
      });
    }

    const now = performance.now();
    state.tracks = state.tracks.filter((track) => now - track.updatedAt <= TRACK_TTL_MS);
    const usedIds = new Set();

    return rawFaces.map((face) => {
      let bestTrack = null;
      let bestIoU = TRACK_IOU_THRESHOLD;
      for (const track of state.tracks) {
        if (usedIds.has(track.id)) continue;
        const iou = computeIoU(face.box, track.box);
        if (iou > bestIoU) {
          bestIoU = iou;
          bestTrack = track;
        }
      }

      if (!bestTrack) {
        bestTrack = { id: state.nextTrackId++, box: face.box, history: [], updatedAt: now };
        state.tracks.push(bestTrack);
      }

      usedIds.add(bestTrack.id);
      bestTrack.box = face.box;
      bestTrack.updatedAt = now;
      bestTrack.history.push({ nearest: face.nearest, prob: face.prob, sim: face.sim });
      if (bestTrack.history.length > TRACK_WINDOW) {
        bestTrack.history.shift();
      }

      const votes = new Map();
      let simSum = 0;
      let probSum = 0;
      for (const entry of bestTrack.history) {
        votes.set(entry.nearest, (votes.get(entry.nearest) || 0) + 1);
        simSum += entry.sim;
        probSum += entry.prob;
      }

      let winner = face.nearest;
      let maxVotes = -1;
      for (const [name, count] of votes.entries()) {
        if (count > maxVotes) {
          maxVotes = count;
          winner = name;
        }
      }

      const avgSim = simSum / bestTrack.history.length;
      const avgProb = probSum / bestTrack.history.length;
      const cls = classifyWithThreshold(winner, avgSim, threshold);
      return {
        ...face,
        nearest: winner,
        sim: avgSim,
        prob: avgProb,
        ...cls,
      };
    });
  }

  // Maps normalized coordinates into the object-fit: contain display rectangle.
  function getContentRect(sourceW, sourceH, stageW, stageH) {
    if (!sourceW || !sourceH || !stageW || !stageH) {
      return { left: 0, top: 0, width: stageW, height: stageH };
    }
    const sourceRatio = sourceW / sourceH;
    const stageRatio = stageW / stageH;
    if (sourceRatio > stageRatio) {
      const width = stageW;
      const height = width / sourceRatio;
      return { left: 0, top: (stageH - height) / 2, width, height };
    }
    const height = stageH;
    const width = height * sourceRatio;
    return { left: (stageW - width) / 2, top: 0, width, height };
  }

  function resizeOverlayCanvas() {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const w = ui.stage.clientWidth;
    const h = ui.stage.clientHeight;
    if (ui.canvas.width !== Math.round(w * dpr) || ui.canvas.height !== Math.round(h * dpr)) {
      ui.canvas.width = Math.round(w * dpr);
      ui.canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
  }

  function drawCornerBox(x, y, w, h, color) {
    const len = Math.min(20, w * 0.25, h * 0.25);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;

    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.globalAlpha = 0.35;
    ctx.stroke();

    ctx.globalAlpha = 1;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, y + len);
    ctx.lineTo(x, y);
    ctx.lineTo(x + len, y);
    ctx.moveTo(x + w - len, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + len);
    ctx.moveTo(x + w, y + h - len);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x + w - len, y + h);
    ctx.moveTo(x + len, y + h);
    ctx.lineTo(x, y + h);
    ctx.lineTo(x, y + h - len);
    ctx.stroke();
  }

  function drawOverlay() {
    const { w: stageW, h: stageH } = resizeOverlayCanvas();
    ctx.clearRect(0, 0, stageW, stageH);

    if (state.mode === "idle" || state.lastDisplayedFaces.length === 0) {
      return;
    }

    const isCamera = state.mode === "camera";
    const sourceW = isCamera ? ui.video.videoWidth : ui.photo.naturalWidth;
    const sourceH = isCamera ? ui.video.videoHeight : ui.photo.naturalHeight;
    const rect = getContentRect(sourceW, sourceH, stageW, stageH);
    const flipX = isCamera && state.mirror;

    ctx.font = '600 13px "Segoe UI Variable Text", "Segoe UI", system-ui, sans-serif';
    ctx.textBaseline = "middle";

    for (const face of state.lastDisplayedFaces) {
      const boxW = face.box.w * rect.width;
      const boxH = face.box.h * rect.height;
      const rawX = face.box.x * rect.width;
      const drawX = flipX ? rect.left + rect.width - rawX - boxW : rect.left + rawX;
      const drawY = rect.top + face.box.y * rect.height;

      const stroke = face.recognized ? "#34c77b" : "#e5655b";
      const tagBg = face.recognized ? "#15442b" : "#5c1f1b";
      const tagFg = face.recognized ? "#ebfff3" : "#fff2f1";
      drawCornerBox(drawX, drawY, boxW, boxH, stroke);

      const text = face.recognized
        ? `${face.label}  p=${face.prob.toFixed(2)}  sim=${face.sim.toFixed(2)}`
        : `${face.label}  sim=${face.sim.toFixed(2)}`;

      const padX = 8;
      const tagH = 24;
      const tagW = ctx.measureText(text).width + padX * 2;
      const clampedX = Math.max(4, Math.min(stageW - tagW - 4, drawX));
      const tagY = drawY >= tagH + 6 ? drawY - tagH - 4 : Math.min(stageH - tagH - 4, drawY + boxH + 4);

      ctx.fillStyle = tagBg;
      ctx.fillRect(clampedX, tagY, tagW, tagH);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.strokeRect(clampedX + 0.5, tagY + 0.5, tagW - 1, tagH - 1);

      ctx.fillStyle = tagFg;
      ctx.fillText(text, clampedX + padX, tagY + tagH / 2);
    }
  }

  function renderResultsList(faces) {
    ui.faceCount.textContent = `${faces.length} wajah`;
    ui.resultsBody.innerHTML = "";

    if (faces.length === 0) {
      const empty = document.createElement("p");
      empty.className = "empty-note";
      empty.textContent =
        state.mode === "idle"
          ? "Belum ada wajah yang dideteksi. Arahkan kamera ke satu atau beberapa wajah, atau unggah foto."
          : "Tidak ada wajah yang lolos skor minimum deteksi pada frame ini.";
      ui.resultsBody.appendChild(empty);
      return;
    }

    for (const face of faces) {
      const row = document.createElement("div");
      row.className = "face-row";

      const top = document.createElement("div");
      top.className = "face-row-top";

      const name = document.createElement("span");
      name.className = "face-name";
      name.textContent = face.label;

      const tag = document.createElement("span");
      tag.className = `status-tag ${face.recognized ? "ok" : "unknown"}`;
      tag.textContent = face.recognized ? "Dikenali" : "Ditolak";

      top.append(name, tag);

      const metrics = document.createElement("div");
      metrics.className = "face-metrics";

      const parts = [
        `sim=${face.sim.toFixed(3)}`,
        `p=${face.prob.toFixed(3)}`,
        `det=${face.det_score.toFixed(2)}`,
      ];
      if (!face.recognized) {
        parts.push(`terdekat=${face.nearest}`);
      }
      for (const part of parts) {
        const span = document.createElement("span");
        span.textContent = part;
        metrics.appendChild(span);
      }

      row.append(top, metrics);
      ui.resultsBody.appendChild(row);
    }
  }

  function applyAndRender(rawFaces, meta) {
    state.lastRawFaces = rawFaces;
    state.lastMeta = meta;
    state.lastDisplayedFaces = smoothFaces(rawFaces);
    drawOverlay();
    renderResultsList(state.lastDisplayedFaces);
    if (meta) {
      ui.telemetry.textContent = `${meta.image_width}x${meta.image_height} | ${meta.inference_ms} ms | ${state.lastDisplayedFaces.length} wajah`;
    }
  }

  function reevaluateCurrentFaces() {
    if (state.mode === "idle") return;
    applyAndRender(state.lastRawFaces, state.lastMeta);
  }

  async function sendFrameBlob(blob) {
    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;

    const form = new FormData();
    form.append("image", blob, "frame.jpg");
    form.append("threshold", ui.thresholdRange.value);
    form.append("min_score", ui.minScoreRange.value);

    const res = await fetch("/api/detect", {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Server mengembalikan status ${res.status}.`);
    }
    return data;
  }

  function stopCameraLoop() {
    if (state.timerId !== null) {
      clearTimeout(state.timerId);
      state.timerId = null;
    }
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
    state.inFlight = false;
  }

  function stopCamera() {
    stopCameraLoop();
    if (state.stream) {
      for (const track of state.stream.getTracks()) {
        track.stop();
      }
      state.stream = null;
    }
    ui.video.srcObject = null;
    ui.video.hidden = true;
    ui.btnCamera.setAttribute("aria-pressed", "false");
    ui.btnCameraLabel.textContent = "Nyalakan kamera";
    clearTracks();
  }

  function clearPhoto(resetToIdle = true) {
    if (state.photoObjectUrl) {
      URL.revokeObjectURL(state.photoObjectUrl);
      state.photoObjectUrl = null;
    }
    state.photoFile = null;
    ui.photo.removeAttribute("src");
    ui.photo.hidden = true;
    ui.btnClearPhoto.hidden = true;
    ui.photoInput.value = "";
    if (resetToIdle) {
      state.mode = "idle";
      ui.stage.dataset.active = "false";
      state.lastRawFaces = [];
      state.lastDisplayedFaces = [];
      state.lastMeta = null;
      drawOverlay();
      renderResultsList([]);
      ui.telemetry.textContent = "Belum ada inferensi.";
      showStageMessage(
        "Kamera belum aktif",
        "Klik Nyalakan kamera untuk menguji wajah langsung, atau pilih satu foto dari perangkat."
      );
      setStatus("idle", "Kamera mati");
    }
  }

  function scheduleNextFrame() {
    if (state.mode !== "camera") return;
    state.timerId = setTimeout(processCameraFrame, FRAME_INTERVAL_MS);
  }

  async function processCameraFrame() {
    if (state.mode !== "camera" || state.inFlight) return;
    if (ui.video.readyState < 2 || !ui.video.videoWidth) {
      scheduleNextFrame();
      return;
    }

    state.inFlight = true;
    try {
      const vw = ui.video.videoWidth;
      const vh = ui.video.videoHeight;
      const scale = vw > MAX_SEND_WIDTH ? MAX_SEND_WIDTH / vw : 1;
      const cw = Math.round(vw * scale);
      const ch = Math.round(vh * scale);
      captureCanvas.width = cw;
      captureCanvas.height = ch;
      captureCtx.drawImage(ui.video, 0, 0, cw, ch);

      const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.8));
      if (!blob || state.mode !== "camera") return;

      const data = await sendFrameBlob(blob);
      if (state.mode !== "camera") return;

      clearError();
      setStatus("live", "Live");
      applyAndRender(data.faces, data);
    } catch (err) {
      if (err.name === "AbortError" || state.mode !== "camera") return;
      setStatus("error", "Gangguan");
      showError(`Gagal memproses frame: ${err.message}`);
    } finally {
      state.inFlight = false;
      scheduleNextFrame();
    }
  }

  function mapCameraError(err) {
    if (!window.isSecureContext && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
      return "Browser memblokir kamera di alamat ini. Buka melalui http://127.0.0.1:5000 atau HTTPS.";
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      return "Browser ini tidak mendukung akses kamera langsung. Gunakan Chrome, Edge, atau Firefox terbaru, atau pakai tombol Cek satu foto.";
    }
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return "Izin kamera ditolak. Aktifkan izin kamera pada ikon gembok di address bar browser lalu klik Nyalakan kamera lagi.";
    }
    if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      return "Tidak ada kamera yang terdeteksi di perangkat ini. Gunakan tombol Cek satu foto untuk menguji file gambar.";
    }
    if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      return "Kamera sedang dipakai aplikasi lain. Tutup aplikasi tersebut lalu coba lagi.";
    }
    return `Kamera tidak bisa dibuka: ${err.message || err.name}`;
  }

  async function startCamera() {
    clearError();
    clearPhoto(false);
    setStatus("loading", "Memuat kamera");
    showStageMessage("Membuka kamera", "Setujui izin akses kamera pada browser jika diminta.");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("error", "Kamera gagal");
      const msg = mapCameraError({ name: "Unsupported" });
      showError(msg);
      showStageMessage("Kamera tidak tersedia", msg);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      state.stream = stream;
      ui.video.srcObject = stream;
      ui.video.hidden = false;
      await ui.video.play();

      state.mode = "camera";
      ui.stage.dataset.active = "true";
      ui.btnCamera.setAttribute("aria-pressed", "true");
      ui.btnCameraLabel.textContent = "Matikan kamera";
      hideStageMessage();
      syncMirrorUI();
      clearTracks();
      setStatus("live", "Live");
      processCameraFrame();
    } catch (err) {
      stopCamera();
      state.mode = "idle";
      ui.stage.dataset.active = "false";
      setStatus("error", "Kamera gagal");
      const msg = mapCameraError(err);
      showError(msg);
      showStageMessage("Kamera gagal dibuka", msg);
    }
  }

  async function analyzePhotoFile(file) {
    if (!file) return;
    clearError();
    stopCamera();
    clearPhoto(false);

    state.photoFile = file;
    state.photoObjectUrl = URL.createObjectURL(file);
    state.mode = "photo";
    ui.stage.dataset.active = "true";
    ui.btnClearPhoto.hidden = false;
    setStatus("loading", "Menganalisis foto");
    showStageMessage("Memproses foto", file.name);

    await new Promise((resolve, reject) => {
      ui.photo.onload = resolve;
      ui.photo.onerror = () => reject(new Error("File tidak bisa ditampilkan sebagai gambar."));
      ui.photo.src = state.photoObjectUrl;
    }).catch((err) => {
      clearPhoto(true);
      setStatus("error", "Foto gagal");
      showError(err.message);
      return null;
    });

    if (state.mode !== "photo") return;
    ui.photo.hidden = false;
    hideStageMessage();

    try {
      const data = await sendFrameBlob(file);
      if (state.mode !== "photo") return;
      setStatus("idle", "Hasil foto");
      applyAndRender(data.faces, data);
    } catch (err) {
      if (err.name === "AbortError" || state.mode !== "photo") return;
      setStatus("error", "Gagal deteksi");
      showError(err.message);
    }
  }

  async function loadModelInfo() {
    try {
      const res = await fetch("/api/info");
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const info = await res.json();
      state.infoLoaded = true;
      state.unknownLabel = info.unknown_label || "Tidak dikenali";

      ui.thresholdRange.value = Number(info.default_threshold).toFixed(2);
      ui.thresholdValue.textContent = Number(info.default_threshold).toFixed(2);
      ui.minScoreRange.value = Number(info.default_min_score).toFixed(2);
      ui.minScoreValue.textContent = Number(info.default_min_score).toFixed(2);

      const parts = [info.detector.replace(".onnx", ""), info.recognizer.replace(".onnx", ""), "XGBoost"];
      ui.subtitle.textContent = `${info.classes.length} kelas aktif (${parts[0]} / ${parts[1]} / ${parts[2]})`;
      ui.classTotal.textContent = info.total_samples ? `${info.total_samples} foto` : `${info.classes.length} kelas`;

      if (info.own_min_sim !== null && info.other_max_sim !== null) {
        ui.thresholdHint.textContent = `Dataset saat ini: kelas lain maks ${info.other_max_sim.toFixed(3)}, kelas sendiri min ${info.own_min_sim.toFixed(3)}.`;
      }

      ui.classList.innerHTML = "";
      for (const name of info.classes) {
        const li = document.createElement("li");
        li.className = "class-item";
        const nameEl = document.createElement("span");
        nameEl.className = "class-name";
        nameEl.textContent = name;
        const countEl = document.createElement("span");
        countEl.className = "class-count";
        const count = info.class_counts ? info.class_counts[name] : null;
        countEl.textContent = count != null ? `${count} foto` : "terdaftar";
        li.append(nameEl, countEl);
        ui.classList.appendChild(li);
      }

      setStatus("idle", "Kamera mati");
    } catch (err) {
      ui.subtitle.textContent = "Server tidak merespons";
      ui.classTotal.textContent = "Gagal";
      ui.classList.innerHTML = "";
      const li = document.createElement("li");
      li.className = "empty-note";
      li.textContent = "Pastikan app.py sedang berjalan lalu muat ulang halaman.";
      ui.classList.appendChild(li);
      setStatus("error", "Offline");
      showError(`Gagal memuat info model: ${err.message}`);
    }
  }

  ui.btnCamera.addEventListener("click", () => {
    if (state.mode === "camera") {
      stopCamera();
      state.mode = "idle";
      ui.stage.dataset.active = "false";
      state.lastRawFaces = [];
      state.lastDisplayedFaces = [];
      state.lastMeta = null;
      drawOverlay();
      renderResultsList([]);
      ui.telemetry.textContent = "Belum ada inferensi.";
      showStageMessage(
        "Kamera dimatikan",
        "Klik Nyalakan kamera untuk kembali menguji wajah langsung, atau pilih satu foto."
      );
      setStatus("idle", "Kamera mati");
    } else {
      startCamera();
    }
  });

  ui.btnMirror.addEventListener("click", () => {
    state.mirror = !state.mirror;
    syncMirrorUI();
  });

  ui.photoInput.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (file) analyzePhotoFile(file);
  });

  ui.btnClearPhoto.addEventListener("click", () => {
    clearPhoto(true);
  });

  ui.thresholdRange.addEventListener("input", () => {
    ui.thresholdValue.textContent = getThreshold().toFixed(2);
    reevaluateCurrentFaces();
  });

  ui.minScoreRange.addEventListener("input", () => {
    ui.minScoreValue.textContent = getMinScore().toFixed(2);
  });

  ui.minScoreRange.addEventListener("change", () => {
    if (state.mode === "photo" && state.photoFile) {
      analyzePhotoFile(state.photoFile);
    }
  });

  ui.smoothToggle.addEventListener("change", () => {
    clearTracks();
    reevaluateCurrentFaces();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.mode === "photo") {
      clearPhoto(true);
    }
  });

  window.addEventListener("resize", () => {
    drawOverlay();
  });

  window.addEventListener("beforeunload", () => {
    stopCamera();
    clearPhoto(false);
  });

  syncMirrorUI();
  loadModelInfo();
})();
