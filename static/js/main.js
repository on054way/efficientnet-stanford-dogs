(() => {
  const tabBtns = document.querySelectorAll(".tab-btn");
  const panels = {
    upload: document.getElementById("panel-upload"),
    camera: document.getElementById("panel-camera"),
  };

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  const video = document.getElementById("camera-video");
  const canvas = document.getElementById("camera-canvas");
  const btnStart = document.getElementById("btn-start-cam");
  const btnSnap = document.getElementById("btn-snap");
  const btnStop = document.getElementById("btn-stop-cam");

  const resultCard = document.getElementById("result-card");
  const resultImage = document.getElementById("result-image");
  const resultPreds = document.getElementById("result-preds");
  const inferenceTimeEl = document.getElementById("inference-time");
  const btnReset = document.getElementById("btn-reset");
  const classMetricsCard = document.getElementById("class-metrics-card");
  const cmTitle = document.getElementById("cm-title");
  const cmPrecision = document.getElementById("cm-precision");
  const cmRecall = document.getElementById("cm-recall");
  const cmF1 = document.getElementById("cm-f1");
  const cmSupport = document.getElementById("cm-support");
  const cmHint = document.getElementById("cm-hint");
  const statusEl = document.getElementById("status");
  const statusText = document.getElementById("status-text");
  const skeletonCard = document.getElementById("skeleton-card");
  const errorEl = document.getElementById("error");

  let stream = null;

  // === Tab switching ===
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      Object.entries(panels).forEach(([key, el]) => {
        el.classList.toggle("hidden", key !== tab);
      });
      if (tab !== "camera") stopCamera();
    });
  });

  // === Drag-and-drop (local file + external URL + HTML image drop) ===
  dropzone.addEventListener("click", () => fileInput.click());

  // Penting: dragover harus preventDefault dan set effect supaya drop event terpicu
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    dropzone.classList.add("drag");
  });
  dropzone.addEventListener("dragenter", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add("drag");
  });
  dropzone.addEventListener("dragleave", (e) => {
    // Hanya hilangkan style kalau benar-benar keluar dari dropzone
    if (e.target === dropzone) dropzone.classList.remove("drag");
  });

  dropzone.addEventListener("drop", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove("drag");
    await handleDrop(e.dataTransfer);
  });

  fileInput.addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) handleFile(f);
  });

  // === Reset button (kembali ke state awal, fokus ke dropzone) ===
  btnReset?.addEventListener("click", () => {
    resultCard.classList.add("hidden");
    classMetricsCard.classList.add("hidden");
    skeletonCard.classList.add("hidden");
    hideError();
    fileInput.value = "";  // clear file input
    setInputVisibility(true);
    // Scroll mulus ke dropzone supaya user langsung tahu mau upload lagi
    document.getElementById("panel-upload")?.scrollIntoView({
      behavior: "smooth",
      block: "start",
    });
  });

  /**
   * Toggle visibility section input (tabs + upload + camera panel).
   * Saat hasil prediksi muncul, kita sembunyikan untuk fokuskan user ke
   * hasil. Reset button akan memunculkan lagi.
   */
  function setInputVisibility(visible) {
    const tabsEl = document.querySelector(".tabs");
    const uploadPanel = document.getElementById("panel-upload");
    const cameraPanel = document.getElementById("panel-camera");
    if (visible) {
      tabsEl?.classList.remove("hidden");
      // Restore panel sesuai tab yang aktif (default Upload)
      const activeTab = document.querySelector(".tab-btn.active")?.dataset.tab || "upload";
      uploadPanel?.classList.toggle("hidden", activeTab !== "upload");
      cameraPanel?.classList.toggle("hidden", activeTab !== "camera");
    } else {
      tabsEl?.classList.add("hidden");
      uploadPanel?.classList.add("hidden");
      cameraPanel?.classList.add("hidden");
      // Kalau kamera aktif, stop stream untuk hemat baterai
      stopCamera();
    }
  }

  // === Paste support (Ctrl+V / Cmd+V image atau URL) ===
  document.addEventListener("paste", async (e) => {
    if (!e.clipboardData) return;

    // Cek apakah ada gambar di clipboard (Print Screen, copy from app, dll)
    for (const item of e.clipboardData.items) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        e.preventDefault();
        const blob = item.getAsFile();
        if (blob) {
          showStatus("Memproses gambar dari clipboard…");
          await handleFile(blob);
        }
        return;
      }
    }

    // Cek URL gambar dari clipboard
    const text = e.clipboardData.getData("text/plain");
    if (text && isProbablyImageUrl(text)) {
      e.preventDefault();
      showStatus("Mengambil gambar dari URL…");
      await handleImageUrl(text.trim());
    }
  });

  /**
   * Tangani DataTransfer dari drop event.
   * Urutan prioritas:
   *   1) File lokal yang VALID (drag dari file explorer / galeri mobile)
   *   2) URL gambar (drag dari Google Images, Pinterest, dll)
   *   3) HTML dengan <img src="..."> (drag dari halaman web)
   *   4) Plain text URL fallback
   *
   * Catatan penting: kalau user drag gambar dari TAB BROWSER LAIN, kadang
   * dt.files berisi entry dengan ukuran 0 byte (browser tidak share image
   * data antar tab karena CORS). Dalam kasus itu kita JANGAN pakai file —
   * fall through ke URL handler.
   */
  async function handleDrop(dt) {
    if (!dt) return;

    // 1) File lokal — tapi hanya kalau file beneran ada isinya
    if (dt.files && dt.files.length > 0) {
      const file = dt.files[0];

      // File 0-byte = drag dari browser tab lain yang gagal share data.
      // Jangan pakai — coba fallback ke URL handler.
      if (file.size === 0) {
        // fall through ke handler URL di bawah
      } else if (file.type.startsWith("image/")) {
        // SVG ditangani di dalam handleFile() (di-rasterize ke PNG via canvas).
        await handleFile(file);
        return;
      } else if (file.type === "" && file.size > 0) {
        // Beberapa browser/OS tidak set MIME type — coba upload aja, server
        // akan deteksi format dari magic bytes.
        await handleFile(file);
        return;
      } else {
        showError(
          `File harus berupa gambar (JPG/PNG/WebP/AVIF/BMP/GIF). ` +
          `Yang di-drop: ${file.type || "tipe tidak dikenal"}.`
        );
        return;
      }
    }

    // 2) URL langsung (text/uri-list adalah standard)
    const uriList = dt.getData("text/uri-list");
    if (uriList) {
      // text/uri-list bisa berisi beberapa URL (1 per baris), comment dimulai dengan #
      const url = uriList
        .split("\n")
        .map((s) => s.trim())
        .find((s) => s && !s.startsWith("#") && /^https?:\/\//i.test(s));
      if (url) {
        // Blob URL (blob:http://...) hanya valid di tab origin yang bikin —
        // backend kita tidak bisa akses. Tolak di frontend.
        if (url.startsWith("blob:")) {
          showError(
            "URL blob (gambar dari tab browser lain) tidak bisa diakses server. " +
            "Coba: klik kanan gambar → 'Save Image As' → upload sebagai file."
          );
          return;
        }
        showStatus("Mengambil gambar dari website…");
        await handleImageUrl(url);
        return;
      }
    }

    // 3) HTML drop — parse <img src="..."> dari konten HTML
    const html = dt.getData("text/html");
    if (html) {
      const match = html.match(/<img[^>]+src\s*=\s*["']([^"']+)["']/i);
      if (match && match[1]) {
        const imgSrc = match[1];
        if (imgSrc.startsWith("data:image/")) {
          // Data URL inline — kirim sebagai base64 langsung
          showStatus("Memproses gambar inline…");
          await postPrediction(JSON.stringify({ image: imgSrc }), true);
          return;
        }
        if (imgSrc.startsWith("blob:")) {
          showError(
            "Gambar dari tab browser lain (blob URL) tidak bisa diakses server. " +
            "Coba: klik kanan gambar → 'Save Image As' → upload sebagai file."
          );
          return;
        }
        if (/^https?:\/\//i.test(imgSrc)) {
          showStatus("Mengambil gambar dari halaman web…");
          await handleImageUrl(imgSrc);
          return;
        }
      }
    }

    // 4) Plain text URL (fallback)
    const text = dt.getData("text/plain") || dt.getData("text");
    if (text && isProbablyImageUrl(text.trim())) {
      showStatus("Mengambil gambar dari URL…");
      await handleImageUrl(text.trim());
      return;
    }

    showError(
      "Tidak menemukan gambar pada item yang di-drop. " +
      "Coba: drag file dari File Explorer, atau drag URL gambar dari Google Images/Wikipedia. " +
      "Catatan: drag dari tab browser lain sering gagal karena pembatasan keamanan browser."
    );
  }

  function isProbablyImageUrl(s) {
    if (!s || typeof s !== "string") return false;
    if (!/^https?:\/\//i.test(s)) return false;
    // Heuristik longgar: URL yang berakhiran ekstensi gambar ATAU
    // URL dari host gambar populer. Kalau bukan, backend tetap coba decode.
    return (
      /\.(jpe?g|png|webp|gif|bmp)(\?|#|$)/i.test(s) ||
      /(googleusercontent|gstatic|imgur|cloudinary|unsplash|pinimg|wikimedia|cdn)/i.test(s)
    );
  }

  /**
   * Rasterize SVG file ke PNG via Canvas API.
   *
   * Kenapa di browser bukan server?
   *  - SVG = XML vektor, model butuh raster pixel (224x224x3 tensor).
   *  - cairosvg/svglib di backend butuh libcairo (tidak ada di Vercel lambda)
   *    atau nambah ~15MB dep (lewati limit Hobby tier 50MB).
   *  - Browser punya SVG renderer built-in (sama dengan yang render <img> tag).
   *  - Hasil PNG aman di-upload sebagai file biasa — backend tidak perlu tahu
   *    awalnya SVG.
   *
   * Keamanan: <img> tag tidak eksekusi <script> di SVG (sandboxed). Tetap
   * cek defensive untuk obvious malicious content.
   */
  async function rasterizeSvgFile(file) {
    const svgText = await file.text();

    // Defensive check — <img> sudah sandbox script eksekusi, tapi lebih aman
    // tolak SVG yang jelas mencurigakan.
    if (/<script[\s>]/i.test(svgText)) {
      throw new Error("SVG mengandung tag <script> — ditolak karena alasan keamanan.");
    }

    const blob = new Blob([svgText], { type: "image/svg+xml" });
    const url = URL.createObjectURL(blob);

    try {
      // Load SVG ke Image element (browser akan render)
      const img = await new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error("SVG malformed atau tidak bisa di-render browser"));
        im.src = url;
      });

      // Render ke canvas 512x512 dengan white background (model expect RGB,
      // bukan RGBA — SVG transparan jadi background putih). Server akan
      // resize lagi ke 224x224.
      const SIZE = 512;
      const canvas = document.createElement("canvas");
      canvas.width = SIZE;
      canvas.height = SIZE;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, SIZE, SIZE);

      // Preserve aspect ratio (object-fit: contain) supaya SVG persegi panjang
      // tidak ke-stretch jadi aneh.
      const naturalW = img.naturalWidth || img.width || SIZE;
      const naturalH = img.naturalHeight || img.height || SIZE;
      const scale = Math.min(SIZE / naturalW, SIZE / naturalH);
      const w = naturalW * scale;
      const h = naturalH * scale;
      const x = (SIZE - w) / 2;
      const y = (SIZE - h) / 2;
      ctx.drawImage(img, x, y, w, h);

      // Convert canvas ke PNG blob, lalu wrap jadi File supaya bisa dipakai
      // FormData seperti file biasa.
      const pngBlob = await new Promise((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error("Canvas gagal export ke PNG"))),
          "image/png"
        );
      });

      const baseName = (file.name || "rasterized").replace(/\.svg$/i, "") || "rasterized";
      return new File([pngBlob], `${baseName}.png`, { type: "image/png" });
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function handleFile(file) {
    // SVG → rasterize ke PNG di browser dulu (zero backend dep, Vercel-friendly)
    const isSvg =
      file.type === "image/svg+xml" ||
      (file.name && /\.svg$/i.test(file.name));
    if (isSvg) {
      showStatus("Mengonversi SVG ke PNG…");
      try {
        file = await rasterizeSvgFile(file);
      } catch (err) {
        hideStatus();
        showError("Gagal proses SVG: " + err.message + ". Coba export SVG ke PNG/JPG dulu.");
        return;
      }
    }

    // Validasi ringan di sisi client: MIME (jika ada) dan ukuran.
    // Server tetap akan validasi ulang dari magic bytes — ini cuma supaya
    // user dapat error langsung tanpa nunggu round-trip.
    if (file.type && !file.type.startsWith("image/") && file.type !== "application/octet-stream") {
      showError(`File harus berupa gambar. Yang dikirim: ${file.type}.`);
      return;
    }
    if (file.size === 0) {
      showError(
        "File kosong (0 bytes). Coba pilih ulang, atau drag dari File Explorer " +
        "(bukan dari tab browser lain)."
      );
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      showError(`Ukuran file (${(file.size / 1024 / 1024).toFixed(1)} MB) melebihi batas 8 MB.`);
      return;
    }
    const form = new FormData();
    form.append("file", file);
    await postPrediction(form);
  }

  async function handleImageUrl(url) {
    await postPrediction(JSON.stringify({ image_url: url }), true);
  }

  // === Camera ===
  btnStart.addEventListener("click", startCamera);
  btnStop.addEventListener("click", stopCamera);
  btnSnap.addEventListener("click", snapAndPredict);

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(
        "Browser tidak mendukung akses kamera. Coba pakai Chrome/Safari versi terbaru."
      );
      return;
    }
    try {
      // Preferensi kamera belakang di smartphone (facingMode: environment).
      // 'ideal' supaya fallback ke kamera depan kalau belakang tidak ada (laptop).
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: { ideal: "environment" },
        },
        audio: false,
      });
      video.srcObject = stream;
      btnStart.disabled = true;
      btnSnap.disabled = false;
      btnStop.disabled = false;
      hideError();
    } catch (err) {
      let msg = "Tidak bisa akses kamera. ";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        msg += "Izin kamera ditolak. Klik ikon kunci di address bar → allow Camera.";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        msg += "Tidak ada kamera terdeteksi di perangkat ini.";
      } else if (err.name === "NotReadableError") {
        msg += "Kamera sedang dipakai aplikasi lain (Zoom, Meet, dll).";
      } else if (location.protocol !== "https:" && location.hostname !== "localhost") {
        msg += "Akses kamera butuh HTTPS. Pakai versi Vercel-nya, atau buka localhost.";
      } else {
        msg += err.message || err.name;
      }
      showError(msg);
    }
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    video.srcObject = null;
    btnStart.disabled = false;
    btnSnap.disabled = true;
    btnStop.disabled = true;
  }

  async function snapAndPredict() {
    if (!stream) return;
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, w, h);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
    await postPrediction(JSON.stringify({ image: dataUrl }), true);
  }

  // === Network ===
  async function postPrediction(body, isJson = false) {
    // Skeleton card menggantikan spinner: user lihat preview struktur hasil
    // (gambar + 3 baris prediksi berkedip) yang lebih informatif daripada
    // bulatan berputar. Spinner status disembunyikan supaya tidak dobel.
    hideStatus();
    hideError();
    resultCard.classList.add("hidden");
    classMetricsCard.classList.add("hidden");
    skeletonCard.classList.remove("hidden");
    skeletonCard.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const opts = { method: "POST" };
      if (isJson) {
        opts.headers = { "Content-Type": "application/json" };
        opts.body = body;
      } else {
        opts.body = body;
      }
      const res = await fetch("/predict", opts);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      renderResult(data);
    } catch (err) {
      showError("Gagal memprediksi: " + err.message);
    } finally {
      skeletonCard.classList.add("hidden");
    }
  }

  function renderResult({ predictions, preview, inference_ms }) {
    if (preview) resultImage.src = preview;

    // Tampilkan waktu inference. Berguna untuk demo skripsi: penguji akan
    // melihat bahwa model sangat cepat (puluhan ms di TFLite quantized).
    if (typeof inference_ms === "number") {
      inferenceTimeEl.innerHTML =
        `⚡ Prediksi dalam <strong>${inference_ms.toFixed(0)} ms</strong>`;
    } else {
      inferenceTimeEl.textContent = "";
    }

    resultPreds.innerHTML = "";
    predictions.forEach((p, idx) => {
      const row = document.createElement("div");
      const isTop = idx === 0;
      // Tier confidence untuk top-1: high (>70%), medium (>40%), low (≤40%)
      const tier = !isTop
        ? ""
        : p.confidence_percent > 70
        ? " confidence-high"
        : p.confidence_percent > 40
        ? " confidence-medium"
        : " confidence-low";
      const tierLabel = !isTop
        ? ""
        : p.confidence_percent > 70
        ? '<span class="confidence-tag">Yakin</span>'
        : p.confidence_percent > 40
        ? '<span class="confidence-tag">Cukup</span>'
        : '<span class="confidence-tag">Ragu</span>';

      row.className = "pred-row" + (isTop ? " top" : "") + tier;
      // Bar dirender dengan width:0 lalu di-set ke target via requestAnimationFrame
      // di bawah, supaya CSS transition `width 0.7s` kepicu (kalau langsung
      // pasang width final, transition tidak jalan karena tidak ada perubahan).
      row.innerHTML = `
        <div class="pred-rank">${p.rank}</div>
        <div>
          <div class="pred-label">${escapeHtml(p.label)}${tierLabel}</div>
          <div class="pred-bar"><span data-target="${p.confidence_percent}"></span></div>
        </div>
        <div class="pred-conf">${p.confidence_percent.toFixed(2)}%</div>
      `;
      resultPreds.appendChild(row);
    });
    resultCard.classList.remove("hidden");

    // Trigger animasi bar di frame berikutnya (double-rAF supaya browser
    // sempat commit state width:0 dulu, baru transisi ke target).
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        resultPreds.querySelectorAll(".pred-bar > span").forEach((bar) => {
          const target = bar.dataset.target;
          if (target) bar.style.width = `${target}%`;
        });
      });
    });

    renderClassMetrics(predictions[0]);

    // Sembunyikan section input supaya tampilan fokus ke hasil.
    // User pakai tombol "Coba lagi" untuk balik ke dropzone.
    setInputVisibility(false);

    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function renderClassMetrics(top1) {
    if (!top1) {
      classMetricsCard.classList.add("hidden");
      return;
    }
    cmTitle.textContent = `Performa Model untuk "${top1.label}"`;
    const cm = top1.class_metrics;
    if (!cm) {
      cmPrecision.textContent = "—";
      cmRecall.textContent = "—";
      cmF1.textContent = "—";
      cmSupport.textContent = "—";
      cmHint.innerHTML =
        '⚠️ <em>per_class_metrics.json</em> belum tersedia. ' +
        'Jalankan ulang notebook langkah 10 di Colab, lalu letakkan file di folder <code>model/</code>.';
    } else {
      cmPrecision.textContent = `${(cm.precision * 100).toFixed(1)}%`;
      cmRecall.textContent = `${(cm.recall * 100).toFixed(1)}%`;
      cmF1.textContent = `${(cm.f1_score * 100).toFixed(1)}%`;
      cmSupport.textContent = `${cm.support} sampel`;
      cmHint.innerHTML =
        `Saat model memprediksi <strong>${escapeHtml(top1.label)}</strong>, ` +
        `<strong>${(cm.precision * 100).toFixed(0)}%</strong> benar. ` +
        `Model berhasil mendeteksi <strong>${(cm.recall * 100).toFixed(0)}%</strong> ` +
        `dari semua ${escapeHtml(top1.label)} yang ada di data validasi ` +
        `(${cm.support} gambar).`;
    }
    classMetricsCard.classList.remove("hidden");
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    })[c]);
  }

  function showStatus(t) { statusText.textContent = t; statusEl.classList.remove("hidden"); }
  function hideStatus() { statusEl.classList.add("hidden"); }
  function showError(t) { errorEl.textContent = t; errorEl.classList.remove("hidden"); }
  function hideError() { errorEl.classList.add("hidden"); }

  // Cegah browser membuka gambar saat user drop di luar dropzone (default behavior)
  ["dragover", "drop"].forEach((evt) => {
    window.addEventListener(evt, (e) => {
      // Hanya cegah default kalau target bukan dropzone (dropzone punya handler sendiri)
      if (!dropzone.contains(e.target)) e.preventDefault();
    });
  });
})();
