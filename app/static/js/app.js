(() => {
  const TAB_META = {
    analyze: [
      "Analyze & Upload",
      "Upload a road photo to detect depression candidates, generate a contrast heatmap, and test atomic spatial + visual deduplication.",
    ],
    map: [
      "Hazard Map",
      "Interactive spatial view of deduplicated hazard reports and IMU roughness breadcrumbs.",
    ],
    detections: [
      "Detections & Dedup",
      "Registry of unique road hazards with merged report counts and evidence links.",
    ],
    roughness: [
      "Roughness Telemetry",
      "Rolling Z-axis linear acceleration standard deviation (Welford ddof=1) for non-visible road degradation.",
    ],
    alerts: [
      "Civic Alerts",
      "Audit trail of municipal redressal alert decisions governed by the 48-hour geospatial cooldown gate.",
    ],
    architecture: [
      "Architecture",
      "Clean production engineering improvements over naive edge-cloud prototypes.",
    ],
  };

  let map = null;
  let mapLayer = null;
  let cachedDetections = [];
  let cachedTelemetry = [];
  let cachedComplaints = [];
  let currentSurface = null;
  let surfYaw = -0.62;
  let surfPitch = 0.56;
  let surfDragging = false;
  let surfLastX = 0;
  let surfLastY = 0;

  const $ = (id) => document.getElementById(id);

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pillClass(label) {
    return `pill pill-${String(label || "").toLowerCase()}`;
  }

  function fmtTime(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  }

  function switchTab(tab) {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tab}`);
    });
    const meta = TAB_META[tab] || TAB_META.analyze;
    $("page-title").textContent = meta[0];
    $("page-subtitle").textContent = meta[1];
    if (tab === "map") {
      setTimeout(() => {
        ensureMap();
        renderMap();
        if (map) map.invalidateSize();
      }, 60);
    }
    if (tab === "roughness") {
      drawRoughnessChart(cachedTelemetry);
    }
  }

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Dropzone UX
  const dropzone = $("dropzone");
  const fileInput = $("file-input");
  const selectedFile = $("selected-file");
  fileInput.addEventListener("change", () => {
    const f = fileInput.files && fileInput.files[0];
    selectedFile.textContent = f ? `Selected: ${f.name} (${(f.size / 1024).toFixed(1)} KB)` : "";
  });
  ["dragover", "dragenter"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      fileInput.files = e.dataTransfer.files;
      fileInput.dispatchEvent(new Event("change"));
    }
  });

  // Browser GPS helper
  $("gps-btn").addEventListener("click", () => {
    if (!navigator.geolocation) {
      showAnalyzeError("Geolocation is unavailable in this browser.");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        $("lat-input").value = pos.coords.latitude.toFixed(6);
        $("lon-input").value = pos.coords.longitude.toFixed(6);
        if (typeof pos.coords.heading === "number" && !Number.isNaN(pos.coords.heading)) {
          $("heading-input").value = Math.round(pos.coords.heading);
        }
      },
      (err) => showAnalyzeError(`GPS unavailable: ${err.message}`)
    );
  });

  function showAnalyzeError(msg) {
    const el = $("analyze-error");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.hidden = false;
      el.textContent = msg;
    }
  }

  function renderResult(data) {
    const det = data.detection;
    $("result-card").hidden = false;
    $("res-title").textContent = `${det.source_filename} (ID #${det.id})`;
    $("res-meta").textContent = `${fmtTime(det.last_seen)} · ${det.resolution} px · ${det.latitude.toFixed(5)}, ${det.longitude.toFixed(5)} · Heading ${det.heading.toFixed(0)}°`;
    const sev = $("res-sev-badge");
    sev.className = pillClass(det.severity);
    sev.textContent = det.severity;

    const dedup = $("res-dedup-badge");
    if (det.was_merged) {
      dedup.className = "pill pill-merged";
      dedup.textContent = `MERGED (#${det.report_count}, sim ${det.match_similarity}, ${det.match_distance_m} m)`;
    } else {
      dedup.className = "pill pill-new";
      dedup.textContent = "NEW HAZARD";
    }

    $("res-cand").textContent = det.candidate_count;
    $("res-largest").textContent = `${det.largest_area_pct.toFixed(2)}%`;
    $("res-edges").textContent = `${det.edge_density_pct.toFixed(2)}%`;
    $("res-latency").textContent = `${data.latency_ms.toFixed(1)} ms`;
    $("res-alert").textContent = data.alert_status;
    $("res-alert-reason").textContent = `Alert gate: ${data.alert_reason} · Engine: ${data.engine}`;

    $("res-orig-img").src = det.original_url;
    $("res-over-img").src = det.overlay_url;
    $("res-heat-img").src = det.heatmap_url;

    if (det.surface_url) {
      loadAndRenderSurface(det.surface_url);
    } else {
      $("surface3d-wrap").hidden = true;
    }
  }

  function infernoColor(t) {
    const v = Math.max(0, Math.min(1, t));
    const stops = [
      [0.0, [10, 8, 30]],
      [0.25, [87, 15, 110]],
      [0.5, [187, 55, 84]],
      [0.75, [249, 142, 9]],
      [1.0, [252, 255, 164]],
    ];
    for (let i = 1; i < stops.length; i++) {
      if (v <= stops[i][0]) {
        const [t0, c0] = stops[i - 1];
        const [t1, c1] = stops[i];
        const f = (v - t0) / (t1 - t0);
        const r = Math.round(c0[0] + (c1[0] - c0[0]) * f);
        const g = Math.round(c0[1] + (c1[1] - c0[1]) * f);
        const b = Math.round(c0[2] + (c1[2] - c0[2]) * f);
        return `rgb(${r},${g},${b})`;
      }
    }
    return "rgb(252,255,164)";
  }

  async function loadAndRenderSurface(surfaceUrl) {
    try {
      const resp = await fetch(surfaceUrl);
      if (!resp.ok) return;
      currentSurface = await resp.json();
      $("surface3d-wrap").hidden = false;
      const g = currentSurface;
      $("surface3d-meta").textContent =
        `Drag to rotate · RANSAC border inliers ${(g.inlier_ratio * 100).toFixed(1)}% · ` +
        `Peak relief ${g.peak_depression_rel.toFixed(3)} · Cavity valid: ${g.is_valid_cavity_rel ? "YES" : "NO"} (relative proxy, not metric depth)`;
      drawSurface3D();
    } catch (_e) {
      $("surface3d-wrap").hidden = true;
    }
  }

  function drawSurface3D() {
    if (!currentSurface) return;
    const canvas = $("surface3d-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = "#081018";
    ctx.fillRect(0, 0, W, H);

    const grid = currentSurface.heights;
    const N = grid.length;
    const scaleZ = Number($("surface3d-scale").value) || 1.4;
    const cosY = Math.cos(surfYaw), sinY = Math.sin(surfYaw);
    const cosP = Math.cos(surfPitch), sinP = Math.sin(surfPitch);

    const proj = (r, c) => {
      const x = (c / (N - 1) - 0.5) * 2.0;
      const y = (r / (N - 1) - 0.5) * 2.0;
      const z = -grid[r][c] * 0.65 * scaleZ; // depressions dip downward
      const rx = x * cosY - y * sinY;
      const ry = x * sinY + y * cosY;
      const rz = z * cosP - ry * sinP;
      const depth = ry * cosP + z * sinP + 3.4;
      const fov = 420 / Math.max(0.8, depth);
      return [W * 0.5 + rx * fov * 1.15, H * 0.44 - rz * fov * 1.05, depth];
    };

    const quads = [];
    for (let r = 0; r < N - 1; r++) {
      for (let c = 0; c < N - 1; c++) {
        const p0 = proj(r, c);
        const p1 = proj(r, c + 1);
        const p2 = proj(r + 1, c + 1);
        const p3 = proj(r + 1, c);
        const val = (grid[r][c] + grid[r][c + 1] + grid[r + 1][c + 1] + grid[r + 1][c]) * 0.25;
        const avgD = (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25;
        quads.push({ p0, p1, p2, p3, val, avgD });
      }
    }
    quads.sort((a, b) => b.avgD - a.avgD);

    ctx.lineWidth = 0.45;
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    for (const q of quads) {
      ctx.beginPath();
      ctx.moveTo(q.p0[0], q.p0[1]);
      ctx.lineTo(q.p1[0], q.p1[1]);
      ctx.lineTo(q.p2[0], q.p2[1]);
      ctx.lineTo(q.p3[0], q.p3[1]);
      ctx.closePath();
      ctx.fillStyle = infernoColor(q.val);
      ctx.fill();
      ctx.stroke();
    }
  }

  const surfCanvas = $("surface3d-canvas");
  if (surfCanvas) {
    surfCanvas.addEventListener("pointerdown", (e) => {
      surfDragging = true;
      surfLastX = e.clientX;
      surfLastY = e.clientY;
    });
    window.addEventListener("pointerup", () => (surfDragging = false));
    window.addEventListener("pointermove", (e) => {
      if (!surfDragging) return;
      surfYaw += (e.clientX - surfLastX) * 0.01;
      surfPitch = Math.max(0.18, Math.min(1.25, surfPitch + (e.clientY - surfLastY) * 0.008));
      surfLastX = e.clientX;
      surfLastY = e.clientY;
      drawSurface3D();
    });
    $("surface3d-scale").addEventListener("input", () => drawSurface3D());
  }

  // Video patrol form
  $("video-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const vf = $("video-input").files && $("video-input").files[0];
    const st = $("video-status");
    if (!vf) {
      st.textContent = "Choose a video file first.";
      return;
    }
    const fd = new FormData();
    fd.append("video", vf);
    fd.append("max_frames", $("video-frames").value);
    fd.append("start_lat", $("vid-lat1").value);
    fd.append("start_lon", $("vid-lon1").value);
    fd.append("end_lat", $("vid-lat2").value);
    fd.append("end_lon", $("vid-lon1").value);
    const btn = $("video-submit");
    btn.disabled = true;
    st.textContent = "Sampling keyframes & deduplicating...";
    try {
      const resp = await fetch("/api/analyze/video", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        st.textContent = data.detail || "Video analysis failed.";
        return;
      }
      st.textContent = `Analyzed ${data.keyframes_analyzed}/${data.total_frames} frames · ${data.new_hazards} new · ${data.merged_duplicates} merged (${data.latency_ms} ms)`;
      $("video-results").hidden = false;
      $("video-tbody").innerHTML = data.frames
        .map(
          (f) => `
        <tr>
          <td>#${f.frame_index}</td>
          <td>#${f.detection_id}</td>
          <td><span class="${pillClass(f.severity)}">${esc(f.severity)}</span></td>
          <td>${f.candidate_count}</td>
          <td><span class="${f.was_merged ? "pill pill-merged" : "pill pill-new"}">${f.was_merged ? "MERGED" : "NEW"}</span></td>
          <td>${f.latitude.toFixed(5)}, ${f.longitude.toFixed(5)}</td>
          <td><a class="btn btn-ghost" style="padding:3px 8px;font-size:0.76rem;" href="${esc(f.overlay_url)}" target="_blank" rel="noopener">View</a></td>
        </tr>`
        )
        .join("");
      await loadAll();
    } catch (err) {
      st.textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  // Complaints form & filter
  $("complaint-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const detVal = $("comp-det-id").value.trim();
    const msg = $("comp-msg");
    try {
      const resp = await fetch("/api/complaints", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: $("comp-title").value.trim(),
          description: $("comp-desc").value.trim(),
          priority: $("comp-priority").value,
          detection_id: detVal ? Number(detVal) : null,
          assigned_to: $("comp-assigned").value.trim() || "municipal-desk",
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        msg.textContent = data.detail || "Could not create complaint.";
        return;
      }
      msg.textContent = `Complaint #${data.id} created (OPEN).`;
      $("comp-title").value = "";
      $("comp-desc").value = "";
      $("comp-det-id").value = "";
      await loadAll();
    } catch (err) {
      msg.textContent = `Error: ${err.message}`;
    }
  });
  $("comp-filter").addEventListener("change", () => renderComplaints(cachedComplaints));

  function renderComplaints(rows) {
    const filter = $("comp-filter").value;
    const filtered = filter ? rows.filter((c) => c.status === filter) : rows;
    const box = $("complaints-list");
    if (!filtered.length) {
      box.innerHTML = '<p class="muted">No matching complaints.</p>';
      return;
    }
    box.innerHTML = filtered
      .map(
        (c) => `
      <div class="feed-item">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong>#${c.id} · ${esc(c.title)}</strong>
          <div style="display:flex;gap:4px;">
            <span class="${pillClass(c.priority)}">${esc(c.priority)}</span>
            <span class="${pillClass(c.status)}">${esc(c.status)}</span>
          </div>
        </div>
        <span class="muted" style="margin:0;font-size:0.8rem;">${esc(c.description)}${c.detection_id ? ` · Detection #${c.detection_id}` : ""}</span>
        <div style="display:flex;gap:6px;align-items:center;margin-top:4px;flex-wrap:wrap;">
          <select class="select-sm" style="padding:3px 6px;font-size:0.76rem;" data-comp-status="${c.id}">
            ${["OPEN", "REPORTED", "RESOLVED"].map((s) => `<option value="${s}" ${c.status === s ? "selected" : ""}>${s}</option>`).join("")}
          </select>
          <span class="muted" style="font-size:0.75rem;margin:0;">${esc(c.assigned_to)}</span>
        </div>
      </div>`
      )
      .join("");
    box.querySelectorAll("[data-comp-status]").forEach((sel) => {
      sel.addEventListener("change", async () => {
        await fetch(`/api/complaints/${sel.dataset.compStatus}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: sel.value }),
        });
        await loadAll();
      });
    });
  }

  // Upload & Analyze
  $("analyze-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    showAnalyzeError("");
    const file = fileInput.files && fileInput.files[0];
    if (!file) {
      showAnalyzeError("Please choose an image file first.");
      return;
    }
    const fd = new FormData();
    fd.append("image", file);
    fd.append("latitude", $("lat-input").value);
    fd.append("longitude", $("lon-input").value);
    fd.append("heading", $("heading-input").value);
    fd.append("reporter_label", $("reporter-input").value);
    fd.append("note", $("note-input").value);

    const btn = $("submit-analyze");
    btn.disabled = true;
    btn.textContent = "Analyzing...";
    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        showAnalyzeError(data.detail || "Upload failed.");
        return;
      }
      renderResult(data);
      await loadAll();
    } catch (err) {
      showAnalyzeError(`Request error: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Analyze & Run Dedup";
    }
  });

  // Telemetry form
  $("telemetry-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const samples = $("tel-samples").value
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n));
    const msg = $("tel-msg");
    if (samples.length < 2) {
      msg.textContent = "Enter at least 2 valid numeric Z-axis acceleration samples.";
      return;
    }
    try {
      const resp = await fetch("/api/telemetry", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          latitude: Number($("tel-lat").value),
          longitude: Number($("tel-lon").value),
          speed_kmh: Number($("tel-speed").value) || 0,
          z_samples: samples,
          session_id: "manual-web",
          device_label: "web-imu-form",
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        msg.textContent = data.detail || "Could not log telemetry.";
        return;
      }
      msg.textContent = `Logged σz = ${data.roughness.toFixed(4)} m/s² (${data.roughness_grade}, n=${data.sample_count}).`;
      await loadAll();
    } catch (err) {
      msg.textContent = `Error: ${err.message}`;
    }
  });

  $("sim-telemetry-btn").addEventListener("click", async () => {
    const msg = $("tel-msg");
    try {
      const resp = await fetch("/api/telemetry/simulate", { method: "POST" });
      const data = await resp.json();
      if (resp.ok) {
        msg.textContent = `Simulated ${data.points_inserted} patrol points (session ${data.session_id}).`;
        await loadAll();
      }
    } catch (err) {
      msg.textContent = `Simulation error: ${err.message}`;
    }
  });

  $("severity-filter").addEventListener("change", () => renderDetections(cachedDetections));
  $("refresh-btn").addEventListener("click", () => loadAll());

  async function deleteDetection(id) {
    const resp = await fetch(`/api/detections/${id}`, { method: "DELETE" });
    if (resp.ok) {
      await loadAll();
    }
  }

  function renderOverview(stats) {
    $("kpi-total").textContent = stats.total_detections.toLocaleString();
    $("kpi-unique").textContent = stats.unique_reports.toLocaleString();
    $("kpi-merged").textContent = stats.merged_duplicates.toLocaleString();
    $("kpi-severe").textContent = stats.critical_or_high.toLocaleString();
    $("kpi-rough").textContent = stats.avg_roughness.toFixed(2);
    $("kpi-tel-count").textContent = stats.telemetry_points.toLocaleString();
    $("engine-badge").textContent = stats.active_engine;
    $("cfg-radius").textContent = stats.dedup_radius_m;
    $("cfg-heading").textContent = stats.dedup_heading_tol_deg;
    $("cfg-sim").textContent = stats.dedup_similarity_threshold;
    $("smtp-status-chip").textContent = stats.email_alerts_enabled ? "SMTP LIVE" : "DRY_RUN (SMTP off)";
  }

  function renderDetections(rows) {
    const filter = $("severity-filter").value;
    const filtered = filter ? rows.filter((r) => r.severity === filter) : rows;
    const tbody = $("detections-tbody");
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="empty">No matching detections.</td></tr>';
      return;
    }
    tbody.innerHTML = filtered
      .map(
        (d) => `
      <tr>
        <td>#${d.id}</td>
        <td>
          <strong>${esc(d.source_filename)}</strong>
          ${d.note ? `<div class="muted" style="font-size:0.78rem;margin:0">${esc(d.note)}</div>` : ""}
        </td>
        <td>${d.latitude.toFixed(5)}, ${d.longitude.toFixed(5)}</td>
        <td>${d.heading.toFixed(0)}°</td>
        <td><span class="${pillClass(d.severity)}">${esc(d.severity)}</span></td>
        <td><strong>${d.report_count}</strong></td>
        <td>${d.candidate_count}</td>
        <td>${d.edge_density_pct.toFixed(2)}%</td>
        <td>
          <div style="display:flex;gap:6px;">
            <a class="btn btn-ghost" style="padding:4px 8px;font-size:0.78rem;" href="${esc(d.overlay_url)}" target="_blank" rel="noopener">View</a>
            <button class="btn btn-danger" type="button" data-del="${d.id}">Del</button>
          </div>
        </td>
      </tr>`
      )
      .join("");
    tbody.querySelectorAll("[data-del]").forEach((btn) => {
      btn.addEventListener("click", () => deleteDetection(btn.dataset.del));
    });
  }

  function renderTelemetry(rows) {
    const tbody = $("telemetry-tbody");
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty">No IMU telemetry yet. Submit samples or simulate a patrol route.</td></tr>';
    } else {
      tbody.innerHTML = rows
        .slice(0, 50)
        .map(
          (t) => `
        <tr>
          <td>${esc(t.session_id)}</td>
          <td>${t.latitude.toFixed(5)}, ${t.longitude.toFixed(5)}</td>
          <td><strong>${t.roughness.toFixed(4)}</strong></td>
          <td>${t.sample_count}</td>
          <td><span class="${pillClass(t.roughness_grade)}">${esc(t.roughness_grade)}</span></td>
          <td>${t.speed_kmh.toFixed(1)} km/h</td>
          <td>${esc(t.device_label)}</td>
        </tr>`
        )
        .join("");
    }
    drawRoughnessChart(rows);
  }

  function drawRoughnessChart(rows) {
    const canvas = $("roughness-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#f9fcff";
    ctx.fillRect(0, 0, w, h);

    if (!rows.length) {
      ctx.fillStyle = "#6b8094";
      ctx.font = "14px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click 'Simulate Patrol Route' or log IMU samples to plot σz", w / 2, h / 2);
      return;
    }

    const ordered = [...rows].slice(0, 30).reverse();
    const maxVal = Math.max(2.6, ...ordered.map((r) => r.roughness));
    const padL = 42, padR = 14, padT = 18, padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Gridlines
    ctx.strokeStyle = "#e1eaf2";
    ctx.lineWidth = 1;
    [0.5, 1.1, 2.0].forEach((thr) => {
      const y = padT + plotH * (1 - thr / maxVal);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = "#6b8094";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(thr.toFixed(1), padL - 6, y + 3);
    });

    // Bars
    const step = plotW / ordered.length;
    const barW = Math.max(4, step * 0.68);
    ordered.forEach((r, idx) => {
      const x = padL + idx * step + (step - barW) / 2;
      const barH = (r.roughness / maxVal) * plotH;
      const y = padT + plotH - barH;
      ctx.fillStyle =
        r.roughness >= 2.0 ? "#c92a2a" :
          r.roughness >= 1.1 ? "#d9480f" :
            r.roughness >= 0.5 ? "#e67700" : "#2b8a3e";
      ctx.fillRect(x, y, barW, Math.max(2, barH));
    });

    ctx.fillStyle = "#486176";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`Recent ${ordered.length} points (σz m/s²)`, padL, h - 8);
  }

  function renderAlerts(rows) {
    const tbody = $("alerts-tbody");
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty">No alert decisions recorded yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows
      .map(
        (a) => `
      <tr>
        <td>${fmtTime(a.created_at)}</td>
        <td>#${a.detection_id}</td>
        <td><span class="${pillClass(a.severity)}">${esc(a.severity)}</span></td>
        <td><span class="${pillClass(a.status)}">${esc(a.status)}</span></td>
        <td>${a.latitude.toFixed(5)}, ${a.longitude.toFixed(5)}</td>
        <td>${esc(a.reason)}</td>
      </tr>`
      )
      .join("");
  }

  function ensureMap() {
    const container = $("hazard-map");
    if (!container) return;
    if (typeof window.L === "undefined") {
      container.innerHTML = '<div style="padding:20px;color:#586c80;">Leaflet map library could not load (offline environment). Use the feed on the right or the Detections tab.</div>';
      return;
    }
    if (!map) {
      map = L.map("hazard-map").setView([18.5204, 73.8567], 14);
      L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        maxZoom: 19,
        attribution: "&copy; OpenStreetMap contributors",
      }).addTo(map);
      mapLayer = L.layerGroup().addTo(map);
    }
  }

  function renderMap() {
    const feed = $("map-feed");
    if (!cachedDetections.length && !cachedTelemetry.length) {
      feed.innerHTML = '<p class="muted">No hazard reports yet. Upload an image in Analyze &amp; Upload.</p>';
    } else {
      feed.innerHTML = cachedDetections
        .map(
          (d) => `
        <div class="feed-item">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong>#${d.id} · ${esc(d.source_filename)}</strong>
            <span class="${pillClass(d.severity)}">${esc(d.severity)}</span>
          </div>
          <span class="muted" style="margin:0;font-size:0.78rem;">
            ${d.latitude.toFixed(5)}, ${d.longitude.toFixed(5)} · Reports: ${d.report_count} · Candidates: ${d.candidate_count}
          </span>
        </div>`
        )
        .join("");
    }

    if (!map || !mapLayer || typeof window.L === "undefined") return;
    mapLayer.clearLayers();
    const bounds = [];

    const sevColor = { CRITICAL: "#c92a2a", HIGH: "#d9480f", MODERATE: "#e67700", LOW: "#2b8a3e" };
    cachedDetections.forEach((d) => {
      const m = L.circleMarker([d.latitude, d.longitude], {
        radius: Math.min(16, 8 + d.report_count * 1.5),
        fillColor: sevColor[d.severity] || "#0b6e7f",
        color: "#ffffff",
        weight: 2,
        fillOpacity: 0.9,
      }).bindPopup(
        `<strong>#${d.id} ${esc(d.severity)}</strong><br/>${esc(d.source_filename)}<br/>Reports merged: ${d.report_count}<br/>Candidates: ${d.candidate_count}`
      );
      m.addTo(mapLayer);
      bounds.push([d.latitude, d.longitude]);
    });

    const roughColor = (v) =>
      v >= 2.0 ? "#c92a2a" : v >= 1.1 ? "#d9480f" : v >= 0.5 ? "#e67700" : "#2b8a3e";

    // Draw color-coded road quality heatmap segments between consecutive telemetry points
    const orderedTel = [...cachedTelemetry].reverse();
    for (let i = 1; i < orderedTel.length; i++) {
      const prev = orderedTel[i - 1];
      const curr = orderedTel[i];
      if (prev.session_id !== curr.session_id) continue;
      L.polyline(
        [
          [prev.latitude, prev.longitude],
          [curr.latitude, curr.longitude],
        ],
        {
          color: roughColor(Math.max(prev.roughness, curr.roughness)),
          weight: 7,
          opacity: 0.72,
          lineCap: "round",
        }
      ).addTo(mapLayer);
    }

    cachedTelemetry.forEach((t) => {
      const c = roughColor(t.roughness);
      const m = L.circleMarker([t.latitude, t.longitude], {
        radius: 5,
        fillColor: c,
        color: "#fff",
        weight: 1.5,
        fillOpacity: 0.9,
      }).bindPopup(`<strong>IMU Roughness</strong><br/>σz = ${t.roughness.toFixed(3)} m/s² (${esc(t.roughness_grade)})`);
      m.addTo(mapLayer);
      bounds.push([t.latitude, t.longitude]);
    });

    if (bounds.length) {
      map.fitBounds(bounds, { padding: [36, 36], maxZoom: 16 });
    }
  }

  async function loadAll() {
    const [ovR, detR, telR, alR, coR] = await Promise.all([
      fetch("/api/overview"),
      fetch("/api/detections"),
      fetch("/api/telemetry"),
      fetch("/api/alerts"),
      fetch("/api/complaints"),
    ]);
    if (ovR.ok) renderOverview(await ovR.json());
    if (detR.ok) {
      cachedDetections = await detR.json();
      renderDetections(cachedDetections);
    }
    if (telR.ok) {
      cachedTelemetry = await telR.json();
      renderTelemetry(cachedTelemetry);
    }
    if (alR.ok) renderAlerts(await alR.json());
    if (coR.ok) {
      cachedComplaints = await coR.json();
      renderComplaints(cachedComplaints);
    }
    if (map) renderMap();
  }

  loadAll().catch(() => { });
})();
