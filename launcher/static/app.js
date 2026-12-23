const elements = {
  serviceOpenjutsu: document.querySelector("#service-openjutsu-button"),
  useMirror: document.querySelector("#use-mirror"),
  mirrorStatus: document.querySelector("#mirror-status"),
  navLinks: [...document.querySelectorAll("[data-view-target]")],
  views: [...document.querySelectorAll("[data-view]")],
  catalogState: document.querySelector("#catalog-state"),
  grid: document.querySelector("#workflow-grid"),
  panel: document.querySelector("#job-panel"),
  kicker: document.querySelector("#job-kicker"),
  title: document.querySelector("#job-title"),
  percent: document.querySelector("#job-percent"),
  track: document.querySelector("#job-panel .progress-track"),
  fill: document.querySelector("#progress-fill"),
  message: document.querySelector("#job-message"),
  metrics: document.querySelector("#job-metrics"),
  warnings: document.querySelector("#job-warnings"),
  nodeChecks: document.querySelector("#job-node-checks"),
  nodeSummary: document.querySelector("#job-node-summary"),
  nodeResults: document.querySelector("#job-node-results"),
  error: document.querySelector("#job-error"),
  cancel: document.querySelector("#cancel-button"),
  restart: document.querySelector("#restart-button"),
  comfy: document.querySelector("#comfy-button"),
  serviceComfy: document.querySelector("#service-comfy-button"),
  serviceJupyter: document.querySelector("#service-jupyter-button"),
  modelDraftList: document.querySelector("#model-draft-list"),
  modelQueueList: document.querySelector("#model-queue-list"),
  customQueueState: document.querySelector("#custom-queue-state"),
  downloadedModelList: document.querySelector("#downloaded-model-list"),
  downloadedModelState: document.querySelector("#downloaded-model-state"),
  nodeDraftList: document.querySelector("#node-draft-list"),
  nodeQueueList: document.querySelector("#node-queue-list"),
  customNodeQueueState: document.querySelector("#custom-node-queue-state"),
  installedNodeList: document.querySelector("#installed-node-list"),
  installedNodeState: document.querySelector("#installed-node-state"),
  customNodeRestart: document.querySelector("#custom-node-restart-button"),
  customNodeRestartError: document.querySelector("#custom-node-restart-error"),
};

const runningStates = new Set(["running"]);
let workflows = [];
let activeWorkflowId = null;
let expandedWorkflowId = null;
const workflowSelections = new Map();
let pollTimer = null;
let customPollTimer = null;
let customNodePollTimer = null;
let comfyRestartPollTimer = null;
let modelLocations = [];
let draftSequence = 0;
let modelDrafts = [];
let nodeDraftSequence = 0;
let nodeDrafts = [];

function escapeText(value) {
  const node = document.createElement("span");
  node.textContent = String(value ?? "");
  return node.innerHTML;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const index = Math.min(
    Math.floor(Math.log(bytes) / Math.log(1024)),
    units.length - 1,
  );
  const value = bytes / 1024 ** index;
  const digits = index >= 3 ? 2 : index >= 2 ? 1 : 0;
  return `${value.toFixed(digits)} ${units[index]}`;
}

function estimatedTransferMinutes(bytes, baseline) {
  const count = Number.isFinite(Number(bytes)) ? Math.max(0, Number(bytes)) : 0;
  const candidate = Number(baseline);
  const rate = Number.isFinite(candidate) && candidate > 0 ? candidate : 57000000;
  return count > 0 ? Math.max(1, Math.ceil(count / rate / 60)) : 0;
}

function comfyUrl(serverUrl) {
  if (serverUrl) return serverUrl;
  const host = window.location.hostname;
  return `${window.location.protocol}//${host}:8188`;
}

function jupyterUrl(serverUrl) {
  if (serverUrl) return serverUrl;
  const host = window.location.hostname;
  return `${window.location.protocol}//${host}:8080`;
}

function updateServiceLinks(status) {
  const appLink = elements.serviceOpenjutsu;
  if (appLink) {
    appLink.hidden = !status.openjutsu_url;
    if (status.openjutsu_url) appLink.href = status.openjutsu_url;
  }
  elements.serviceComfy.href = comfyUrl(status.comfy_url);
  elements.serviceJupyter.href = jupyterUrl(status.jupyter_url);
}

function selectView(viewName, updateHash = true) {
  const allowedViews = new Set(["workflows", "custom-models", "custom-nodes"]);
  const selected = allowedViews.has(viewName) ? viewName : "workflows";
  elements.views.forEach((view) => {
    view.hidden = view.dataset.view !== selected;
  });
  elements.navLinks.forEach((link) => {
    link.classList.toggle("is-active", link.dataset.viewTarget === selected);
  });
  if (updateHash) {
    window.history.replaceState(null, "", `#${selected}`);
  }
}

function selectedResources(workflow) {
  if (!workflowSelections.has(workflow.id)) {
    workflowSelections.set(
      workflow.id,
      new Set(
        (workflow.resources || [])
          .filter((resource) => resource.selected_by_default !== false)
          .map((resource) => resource.id),
      ),
    );
  }
  return workflowSelections.get(workflow.id);
}

function workflowResourceGroups(workflow) {
  const groups = new Map();
  (workflow.resources || []).forEach((resource) => {
    const key = resource.category || "other";
    if (!groups.has(key)) {
      groups.set(key, {
        label: resource.category_label || "Supporting resources",
        resources: [],
      });
    }
    groups.get(key).resources.push(resource);
  });
  return [...groups.values()];
}

function resourcePanel(workflow, isBusy) {
  const selection = selectedResources(workflow);
  const groups = workflowResourceGroups(workflow);
  const selectedCount = (workflow.resources || []).filter((resource) =>
    selection.has(resource.id),
  ).length;
  const selectedBytes = (workflow.resources || []).reduce(
    (total, resource) => total + (selection.has(resource.id) ? Number(resource.size_bytes || 0) : 0),
    0,
  );
  const controlsDisabled = isBusy || workflow.disabled;

  return `
    <div class="workflow-resource-panel">
      <div class="resource-toolbar">
        <span><strong>${selectedCount}</strong> of ${(workflow.resources || []).length} selected · ${escapeText(formatBytes(selectedBytes) || "0 B")}</span>
        <span class="resource-toolbar-actions">
          <button type="button" data-select-all="${escapeText(workflow.id)}" ${controlsDisabled ? "disabled" : ""}>ALL</button>
          <button type="button" data-select-none="${escapeText(workflow.id)}" ${controlsDisabled ? "disabled" : ""}>NONE</button>
        </span>
      </div>
      <div class="resource-groups">
        ${groups
          .map(
            (group) => `
              <fieldset class="resource-group">
                <legend>${escapeText(group.label)}</legend>
                ${group.resources
                  .map(
                    (resource) => `
                      <label class="resource-option">
                        <input
                          type="checkbox"
                          data-workflow-resource="${escapeText(workflow.id)}"
                          data-resource-id="${escapeText(resource.id)}"
                          ${selection.has(resource.id) ? "checked" : ""}
                          ${controlsDisabled ? "disabled" : ""}
                        />
                        <span class="resource-option-copy">
                          <span>${escapeText(resource.name)}</span>
                          <small>${escapeText(formatBytes(Number(resource.size_bytes || 0)) || "Size unknown")}</small>
                        </span>
                      </label>
                    `,
                  )
                  .join("")}
              </fieldset>
            `,
          )
          .join("")}
      </div>
      <button
        class="button button-primary workflow-install-button"
        type="button"
        data-install-workflow="${escapeText(workflow.id)}"
        ${controlsDisabled ? "disabled" : ""}
      >
        INSTALL SELECTED <span aria-hidden="true">&rarr;</span>
      </button>
    </div>
  `;
}

function renderWorkflows(isBusy = false) {
  elements.grid.innerHTML = workflows
    .map((workflow, index) => {
      const disabled = workflow.disabled;
      const selected = workflow.id === activeWorkflowId;
      const expanded = workflow.id === expandedWorkflowId;
      const selection = selectedResources(workflow);
      const selectedBytes = (workflow.resources || []).reduce(
        (total, resource) => total + (selection.has(resource.id) ? Number(resource.size_bytes || 0) : 0),
        0,
      );
      const minutes = estimatedTransferMinutes(selectedBytes, workflow.download_estimates?.baseline_bytes_per_second);
      const estimateText = minutes ? `~${minutes} min transfer if missing` : "No model downloads selected";
      return `
        <article
          class="workflow-card${selected ? " is-selected" : ""}${expanded ? " is-expanded" : ""}${isBusy ? " is-busy" : ""}"
          data-workflow-id="${escapeText(workflow.id)}"
        >
          <button
            class="workflow-card-toggle"
            type="button"
            data-toggle-workflow="${escapeText(workflow.id)}"
            aria-expanded="${expanded}"
            ${disabled ? "disabled" : ""}
          >
            <span class="workflow-meta">
              <span class="workflow-number">${String(index + 1).padStart(2, "0")}</span>
              <span class="workflow-badge">${escapeText(workflow.badge || "READY")}</span>
            </span>
            <h3>${escapeText(workflow.title)}</h3>
            <p class="workflow-description">${escapeText(workflow.description)}</p>
            <span class="workflow-card-footer">
              <span class="workflow-size">${escapeText(formatBytes(selectedBytes) || workflow.estimated_size || "")}<small class="workflow-estimate">${escapeText(estimateText)}</small>${workflow.runtime_note ? `<small class="workflow-runtime-note">${escapeText(workflow.runtime_note)}</small>` : ""}</span>
              <span class="workflow-expand-label">${expanded ? "HIDE OPTIONS" : "CHOOSE RESOURCES"}</span>
            </span>
          </button>
          ${expanded ? resourcePanel(workflow, isBusy) : ""}
        </article>
      `;
    })
    .join("");

  elements.grid.querySelectorAll("[data-toggle-workflow]").forEach((button) => {
    button.addEventListener("click", () => {
      expandedWorkflowId = expandedWorkflowId === button.dataset.toggleWorkflow
        ? null
        : button.dataset.toggleWorkflow;
      renderWorkflows(isBusy);
    });
  });
  elements.grid.querySelectorAll("[data-workflow-resource]").forEach((input) => {
    input.addEventListener("change", () => {
      const selection = workflowSelections.get(input.dataset.workflowResource);
      const resources = workflows.find((w) => w.id === input.dataset.workflowResource).resources;
      const item = resources.find((r) => r.id === input.dataset.resourceId);
      const bundle = item.option ? resources.filter((r) => r.option === item.option) : [item];
      bundle.forEach((r) => {
        if (input.checked) selection.add(r.id);
        else selection.delete(r.id);
      });
      renderWorkflows(isBusy);
    });
  });
  elements.grid.querySelectorAll("[data-select-all]").forEach((button) => {
    button.addEventListener("click", () => {
      const workflow = workflows.find((item) => item.id === button.dataset.selectAll);
      workflowSelections.set(workflow.id, new Set((workflow.resources || []).map((item) => item.id)));
      renderWorkflows(isBusy);
    });
  });
  elements.grid.querySelectorAll("[data-select-none]").forEach((button) => {
    button.addEventListener("click", () => {
      workflowSelections.set(button.dataset.selectNone, new Set());
      renderWorkflows(isBusy);
    });
  });
  elements.grid.querySelectorAll("[data-install-workflow]").forEach((button) => {
    button.addEventListener("click", () => startWorkflow(button.dataset.installWorkflow));
  });
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status}).`);
  }
  return data;
}

let mirrorSettings = null;

function renderMirrorSettings(settings) {
  mirrorSettings = settings;
  elements.useMirror.checked = settings.use_mirror;
  elements.mirrorStatus.classList.remove("is-error");
  elements.mirrorStatus.textContent = settings.use_mirror
    ? `Mirror mode: HF-Mirror + GitHub proxy. Civitai uses matching HF copies${settings.civitai ? " or your configured mirror." : "; other files need a configured mirror."}${settings.send_tokens ? "" : " Private/gated files need trusted mirror authentication."}`
    : "Direct downloads. Enable mirrors for restricted networks, including mainland China.";
}

async function loadMirrorSettings() {
  try {
    renderMirrorSettings(await fetchJson("/api/network-settings"));
    elements.useMirror.disabled = false;
  } catch (error) {
    elements.mirrorStatus.textContent = `Download settings unavailable: ${error.message}`;
    elements.mirrorStatus.classList.add("is-error");
  }
}

elements.useMirror.addEventListener("change", async () => {
  elements.useMirror.disabled = true;
  try {
    renderMirrorSettings(await fetchJson("/api/network-settings", {
      method: "PUT", body: JSON.stringify({use_mirror: elements.useMirror.checked}),
    }));
  } catch (error) {
    elements.useMirror.checked = Boolean(mirrorSettings?.use_mirror);
    elements.mirrorStatus.textContent = error.message;
    elements.mirrorStatus.classList.add("is-error");
  } finally {
    elements.useMirror.disabled = false;
  }
});

async function loadCatalog() {
  try {
    const catalog = await fetchJson("/api/catalog");
    workflows = catalog.workflows || [];
    elements.catalogState.textContent = `${workflows.filter((item) => !item.disabled).length} available`;
    renderWorkflows(false);
  } catch (error) {
    elements.catalogState.textContent = "Catalog unavailable";
    elements.grid.innerHTML = `<p class="job-error">${escapeText(error.message)}</p>`;
  }
}

async function startWorkflow(workflowId) {
  try {
    activeWorkflowId = workflowId;
    renderWorkflows(true);
    const status = await fetchJson(`/api/install/${encodeURIComponent(workflowId)}`, {
      method: "POST",
      body: JSON.stringify({
        selected_resources: [...(workflowSelections.get(workflowId) || [])],
      }),
    });
    updatePanel(status);
    beginPolling();
    elements.panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    renderWorkflows(false);
    showImmediateError(error.message);
  }
}

function showImmediateError(message) {
  elements.panel.hidden = false;
  elements.panel.className = "job-panel is-error";
  elements.kicker.textContent = "ERROR";
  elements.title.textContent = "Could not start workflow";
  elements.percent.textContent = "0%";
  elements.fill.style.width = "0%";
  elements.warnings.textContent = "";
  elements.warnings.hidden = true;
  elements.error.textContent = message;
  elements.error.hidden = false;
  elements.cancel.hidden = true;
  elements.restart.hidden = true;
  elements.comfy.hidden = true;
}

function updatePanel(status) {
  updateServiceLinks(status);
  const percent = Math.max(0, Math.min(100, Number(status.percent || 0)));
  const isComplete = status.status === "complete";
  const isError = status.status === "error";
  const isRunning = runningStates.has(status.status);

  elements.panel.hidden = status.status === "idle";
  elements.panel.className = `job-panel${isComplete ? " is-complete" : ""}${isError ? " is-error" : ""}`;
  elements.kicker.textContent = String(status.stage || status.status).toUpperCase();
  elements.title.textContent = status.title || "Workflow setup";
  elements.percent.textContent = `${Math.round(percent)}%`;
  elements.fill.style.width = `${percent}%`;
  elements.track.setAttribute("aria-valuenow", String(Math.round(percent)));
  elements.message.textContent = status.message || "";

  const metrics = [];
  if (status.file_downloaded_bytes > 0 || status.file_total_bytes > 0) {
    const downloaded = formatBytes(status.file_downloaded_bytes);
    const total = formatBytes(status.file_total_bytes);
    metrics.push(total ? `${downloaded} / ${total}` : downloaded);
  }
  const speed = Number(status.bytes_per_second || 0);
  const isDownloadingFile =
    isRunning && status.stage === "downloading" && Boolean(status.current_file);
  if (speed > 0) {
    metrics.push(`${formatBytes(speed)}/s`);
  } else if (isDownloadingFile) {
    metrics.push(status.file_downloaded_bytes > 0 ? "0 B/s" : "Measuring speed…");
  }
  if (status.file_count > 1 && status.file_index > 0) {
    metrics.push(`File ${status.file_index} of ${status.file_count}`);
  }
  elements.metrics.textContent = metrics.filter(Boolean).join(" · ");

  const warnings = Array.isArray(status.warnings) ? status.warnings : [];
  elements.warnings.innerHTML = warnings.length
    ? `<strong>Setup warnings</strong><ul>${warnings
        .map((warning) => `<li>${escapeText(warning)}</li>`)
        .join("")}</ul>`
    : "";
  elements.warnings.hidden = warnings.length === 0;
  const checks = Array.isArray(status.node_checks) ? status.node_checks : [];
  elements.nodeChecks.hidden = checks.length === 0;
  const verified = checks.filter((check) => check.status === "verified").length;
  elements.nodeSummary.textContent = `${verified} / ${checks.length} custom-node packs verified`;
  elements.nodeResults.innerHTML = checks.map((check) =>
    `<li><strong>${escapeText(check.name)}</strong> — ${escapeText(check.message || check.status)}</li>`
  ).join("");
  if (isError && checks.length) elements.nodeChecks.open = true;
  elements.error.textContent = status.error || "";
  elements.error.hidden = !status.error;
  elements.cancel.hidden = !isRunning;
  elements.restart.hidden = !(!isRunning && status.restart_required);
  elements.comfy.hidden = !isComplete;
  if (isComplete) {
    elements.comfy.href = comfyUrl(status.comfy_url);
  }

  activeWorkflowId = isRunning || isComplete ? status.workflow_id : null;
  renderWorkflows(isRunning);
}

function beginPolling() {
  window.clearInterval(pollTimer);
  pollTimer = window.setInterval(pollStatus, 500);
}

function restartButtons() {
  return [elements.restart, elements.customNodeRestart];
}

function setRestartButtonsBusy(isBusy) {
  restartButtons().forEach((button) => {
    button.disabled = isBusy;
    button.textContent = isBusy ? "RESTARTING…" : "RESTART COMFYUI";
  });
}

async function refreshAfterComfyRestart() {
  try {
    const status = await fetchJson("/api/status");
    if (status.status !== "idle") updatePanel(status);
  } catch {
    // The workflow status is optional on the custom-nodes page.
  }
  try {
    await loadCustomNodes();
  } catch {
    // Preserve the existing custom-node display during a short proxy interruption.
  }
}

async function pollComfyRestart() {
  try {
    const state = await fetchJson("/api/comfy-restart");
    if (state.status === "restarting") return;
    window.clearInterval(comfyRestartPollTimer);
    setRestartButtonsBusy(false);
    if (state.status === "ready") {
      elements.error.hidden = true;
      elements.customNodeRestartError.hidden = true;
      await refreshAfterComfyRestart();
      return;
    }
    if (state.status === "error") {
      const message = state.error || "ComfyUI restart failed.";
      elements.error.textContent = message;
      elements.error.hidden = elements.panel.hidden;
      elements.customNodeRestartError.textContent = message;
      elements.customNodeRestartError.hidden = false;
    }
  } catch {
    // A short interruption is expected while ComfyUI is restarting.
  }
}

function beginComfyRestartPolling() {
  window.clearInterval(comfyRestartPollTimer);
  comfyRestartPollTimer = window.setInterval(pollComfyRestart, 1000);
}

async function restartComfyUI() {
  setRestartButtonsBusy(true);
  elements.error.hidden = true;
  elements.customNodeRestartError.hidden = true;
  try {
    await fetchJson("/api/comfy-restart", { method: "POST" });
    beginComfyRestartPolling();
  } catch (error) {
    setRestartButtonsBusy(false);
    elements.error.textContent = error.message;
    elements.error.hidden = elements.panel.hidden;
    elements.customNodeRestartError.textContent = error.message;
    elements.customNodeRestartError.hidden = false;
  }
}

async function pollStatus() {
  try {
    const status = await fetchJson("/api/status");
    updatePanel(status);
    if (!runningStates.has(status.status)) {
      window.clearInterval(pollTimer);
    }
  } catch {
    // A short proxy interruption should not discard the visible progress.
  }
}

function createDraft() {
  draftSequence += 1;
  return {
    id: `draft-${draftSequence}`,
    url: "",
    location: "",
    customFolder: "",
  };
}

function locationLabel(location) {
  return location
    .split("/")
    .map((part) => part.replaceAll("_", " "))
    .join(" / ");
}

function locationOptions(selected) {
  const standard = modelLocations
    .map((location) => `
      <option value="${escapeText(location)}" ${selected === location ? "selected" : ""}>
        ${escapeText(locationLabel(location))}
      </option>
    `)
    .join("");
  return `
    <option value="">Model location</option>
    ${standard}
    <option value="__custom__" ${selected === "__custom__" ? "selected" : ""}>+ Create custom folder</option>
  `;
}

function resolvedDraftLocation(draft) {
  return draft.location === "__custom__" ? draft.customFolder.trim() : draft.location;
}

function ensureTrailingDraft() {
  const last = modelDrafts.at(-1);
  if (!last || last.url || last.location || last.customFolder) {
    const draft = createDraft();
    modelDrafts.push(draft);
    elements.modelDraftList.append(createDraftRow(draft));
  }
}

function createDraftRow(draft) {
  const row = document.createElement("div");
  row.className = "model-draft-row";
  row.dataset.draftId = draft.id;
  row.innerHTML = `
    <label class="model-field">
      <span class="sr-only">Model link</span>
      <input class="model-input model-url-input" type="url" placeholder="Model link" autocomplete="off" />
    </label>
    <label class="model-field">
      <span class="sr-only">Model location</span>
      <select class="model-select model-location-select">${locationOptions(draft.location)}</select>
      <input
        class="model-input custom-folder-input"
        type="text"
        placeholder="Custom folder, e.g. sams"
        autocomplete="off"
        ${draft.location === "__custom__" ? "" : "hidden"}
      />
    </label>
    <button class="button button-primary download-model-button" type="button" disabled>DOWNLOAD</button>
    <p class="draft-error" hidden></p>
  `;

  const urlInput = row.querySelector(".model-url-input");
  const locationSelect = row.querySelector(".model-location-select");
  const customFolderInput = row.querySelector(".custom-folder-input");
  const downloadButton = row.querySelector(".download-model-button");
  const error = row.querySelector(".draft-error");
  urlInput.value = draft.url;
  customFolderInput.value = draft.customFolder;

  function syncDraft() {
    draft.url = urlInput.value.trim();
    draft.location = locationSelect.value;
    draft.customFolder = customFolderInput.value;
    customFolderInput.hidden = draft.location !== "__custom__";
    downloadButton.disabled = !(draft.url && resolvedDraftLocation(draft));
    error.hidden = true;
    ensureTrailingDraft();
  }

  urlInput.addEventListener("input", syncDraft);
  locationSelect.addEventListener("change", () => {
    syncDraft();
    if (draft.location === "__custom__") customFolderInput.focus();
  });
  customFolderInput.addEventListener("input", syncDraft);
  downloadButton.addEventListener("click", async () => {
    downloadButton.disabled = true;
    error.hidden = true;
    try {
      await fetchJson("/api/custom-models", {
        method: "POST",
        body: JSON.stringify({
          url: draft.url,
          location: resolvedDraftLocation(draft),
        }),
      });
      modelDrafts = modelDrafts.filter((item) => item.id !== draft.id);
      row.remove();
      ensureTrailingDraft();
      await loadCustomModels();
      beginCustomPolling();
    } catch (requestError) {
      error.textContent = requestError.message;
      error.hidden = false;
      downloadButton.disabled = false;
    }
  });

  return row;
}

function renderDrafts() {
  elements.modelDraftList.innerHTML = "";
  if (!modelDrafts.length) modelDrafts.push(createDraft());
  modelDrafts.forEach((draft) => elements.modelDraftList.append(createDraftRow(draft)));
  ensureTrailingDraft();
}

function modelStatusLabel(status) {
  if (status === "skipped") return "FOUND";
  return String(status || "queued").toUpperCase();
}

function modelJobMarkup(item) {
  const percent = Math.max(0, Math.min(100, Number(item.percent || 0)));
  const metrics = [];
  if (item.downloaded_bytes || item.total_bytes) {
    const downloaded = formatBytes(Number(item.downloaded_bytes || 0));
    const total = formatBytes(Number(item.total_bytes || 0));
    metrics.push(total ? `${downloaded} / ${total}` : downloaded);
  }
  if (item.bytes_per_second > 0) {
    metrics.push(`${formatBytes(Number(item.bytes_per_second))}/s`);
  }
  const path = `models/${item.location}/${item.filename}`;
  return `
    <article class="model-job">
      <div class="model-job-topline">
        <div class="model-job-name">
          <strong title="${escapeText(item.filename)}">${escapeText(item.filename)}</strong>
          <span title="${escapeText(path)}">${escapeText(path)} · ${escapeText(item.source_host)}</span>
        </div>
        <span class="model-status is-${escapeText(item.status)}">${escapeText(modelStatusLabel(item.status))}</span>
      </div>
      <div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(percent)}">
        <div class="progress-fill" style="width: ${percent}%"></div>
      </div>
      <div class="model-job-details">
        <p>${escapeText(item.message || "")}</p>
        <p>${escapeText(metrics.join(" · "))}</p>
      </div>
      ${item.error ? `<p class="model-job-error">${escapeText(item.error)}</p>` : ""}
    </article>
  `;
}

function renderCustomModels(state) {
  modelLocations = state.locations || [];
  const queue = state.queue || [];
  const downloaded = state.downloaded || [];
  const activeCount = queue.filter((item) => ["queued", "downloading"].includes(item.status)).length;

  elements.customQueueState.textContent = `${activeCount} queued`;
  elements.modelQueueList.innerHTML = queue.map(modelJobMarkup).join("");
  elements.downloadedModelState.textContent = `${downloaded.length} ${downloaded.length === 1 ? "model" : "models"}`;
  elements.downloadedModelList.innerHTML = downloaded.length
    ? downloaded.map(modelJobMarkup).join("")
    : '<p class="empty-state">Completed downloads will appear here.</p>';

  return activeCount > 0;
}

async function loadCustomModels() {
  const state = await fetchJson("/api/custom-models");
  const hasActiveDownloads = renderCustomModels(state);
  if (!modelDrafts.length) renderDrafts();
  return hasActiveDownloads;
}

function beginCustomPolling() {
  window.clearInterval(customPollTimer);
  customPollTimer = window.setInterval(async () => {
    try {
      const hasActiveDownloads = await loadCustomModels();
      if (!hasActiveDownloads) window.clearInterval(customPollTimer);
    } catch {
      // Preserve the current queue display during a short proxy interruption.
    }
  }, 700);
}

function createNodeDraft() {
  nodeDraftSequence += 1;
  return {
    id: `node-draft-${nodeDraftSequence}`,
    url: "",
  };
}

function ensureTrailingNodeDraft() {
  const last = nodeDrafts.at(-1);
  if (!last || last.url) {
    const draft = createNodeDraft();
    nodeDrafts.push(draft);
    elements.nodeDraftList.append(createNodeDraftRow(draft));
  }
}

function createNodeDraftRow(draft) {
  const row = document.createElement("div");
  row.className = "node-draft-row";
  row.dataset.nodeDraftId = draft.id;
  row.innerHTML = `
    <label class="model-field">
      <span class="sr-only">GitHub repository link</span>
      <input
        class="model-input node-url-input"
        type="url"
        placeholder="GitHub repository link"
        autocomplete="off"
      />
    </label>
    <button class="button button-primary download-model-button" type="button" disabled>INSTALL</button>
    <p class="draft-error" hidden></p>
  `;

  const urlInput = row.querySelector(".node-url-input");
  const installButton = row.querySelector(".download-model-button");
  const error = row.querySelector(".draft-error");
  urlInput.value = draft.url;

  urlInput.addEventListener("input", () => {
    draft.url = urlInput.value.trim();
    installButton.disabled = !draft.url;
    error.hidden = true;
    ensureTrailingNodeDraft();
  });

  installButton.addEventListener("click", async () => {
    installButton.disabled = true;
    error.hidden = true;
    try {
      await fetchJson("/api/custom-nodes", {
        method: "POST",
        body: JSON.stringify({url: draft.url}),
      });
      nodeDrafts = nodeDrafts.filter((item) => item.id !== draft.id);
      row.remove();
      ensureTrailingNodeDraft();
      await loadCustomNodes();
      beginCustomNodePolling();
    } catch (requestError) {
      error.textContent = requestError.message;
      error.hidden = false;
      installButton.disabled = false;
    }
  });

  return row;
}

function renderNodeDrafts() {
  elements.nodeDraftList.innerHTML = "";
  if (!nodeDrafts.length) nodeDrafts.push(createNodeDraft());
  nodeDrafts.forEach((draft) => elements.nodeDraftList.append(createNodeDraftRow(draft)));
  ensureTrailingNodeDraft();
}

function customNodeMarkup(item) {
  const percent = Math.max(0, Math.min(100, Number(item.percent || 0)));
  const path = `custom_nodes/${item.name}`;
  return `
    <article class="model-job">
      <div class="model-job-topline">
        <div class="model-job-name">
          <strong title="${escapeText(item.name)}">${escapeText(item.name)}</strong>
          <span title="${escapeText(path)}">${escapeText(path)} · ${escapeText(item.source_host)}</span>
        </div>
        <span class="model-status is-${escapeText(item.status)}">${escapeText(modelStatusLabel(item.status))}</span>
      </div>
      <div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(percent)}">
        <div class="progress-fill" style="width: ${percent}%"></div>
      </div>
      <div class="model-job-details">
        <p>${escapeText(item.message || "")}</p>
        <p>${item.restart_required ? "RESTART REQUIRED" : ""}</p>
      </div>
      ${item.error ? `<p class="model-job-error">${escapeText(item.error)}</p>` : ""}
    </article>
  `;
}

function renderCustomNodes(state) {
  const queue = state.queue || [];
  const installed = state.downloaded || [];
  const activeCount = queue.filter((item) => ["queued", "cloning", "installing"].includes(item.status)).length;

  elements.customNodeQueueState.textContent = `${activeCount} queued`;
  elements.nodeQueueList.innerHTML = queue.map(customNodeMarkup).join("");
  elements.installedNodeState.textContent = `${installed.length} ${installed.length === 1 ? "node" : "nodes"}`;
  elements.installedNodeList.innerHTML = installed.length
    ? installed.map(customNodeMarkup).join("")
    : '<p class="empty-state">Completed custom nodes will appear here.</p>';
  const needsRestart = installed.some((item) => item.restart_required);
  elements.customNodeRestart.hidden = !needsRestart || activeCount > 0;
  return activeCount > 0;
}

async function loadCustomNodes() {
  const state = await fetchJson("/api/custom-nodes");
  const hasActiveInstalls = renderCustomNodes(state);
  if (!nodeDrafts.length) renderNodeDrafts();
  return hasActiveInstalls;
}

function beginCustomNodePolling() {
  window.clearInterval(customNodePollTimer);
  customNodePollTimer = window.setInterval(async () => {
    try {
      const hasActiveInstalls = await loadCustomNodes();
      if (!hasActiveInstalls) window.clearInterval(customNodePollTimer);
    } catch {
      // Preserve the current queue display during a short proxy interruption.
    }
  }, 700);
}

elements.navLinks.forEach((link) => {
  link.addEventListener("click", () => selectView(link.dataset.viewTarget));
});

elements.cancel.addEventListener("click", async () => {
  elements.cancel.disabled = true;
  try {
    const status = await fetchJson("/api/cancel", { method: "POST" });
    updatePanel(status);
  } finally {
    elements.cancel.disabled = false;
  }
});

elements.restart.addEventListener("click", restartComfyUI);
elements.customNodeRestart.addEventListener("click", restartComfyUI);

async function initialise() {
  const requestedView = window.location.hash.replace("#", "");
  const initialView = ["workflows", "custom-models", "custom-nodes"].includes(requestedView)
    ? requestedView
    : "workflows";
  selectView(initialView, false);
  await Promise.all([loadCatalog(), loadMirrorSettings()]);
  try {
    if (await loadCustomModels()) beginCustomPolling();
  } catch {
    renderDrafts();
    elements.customQueueState.textContent = "Queue unavailable";
  }
  try {
    if (await loadCustomNodes()) beginCustomNodePolling();
  } catch {
    renderNodeDrafts();
    elements.customNodeQueueState.textContent = "Queue unavailable";
  }

  try {
    const status = await fetchJson("/api/status");
    updateServiceLinks(status);
    if (status.status !== "idle") {
      activeWorkflowId = status.workflow_id;
      updatePanel(status);
      if (runningStates.has(status.status)) beginPolling();
    }
  } catch {
    // Catalog errors already provide a useful first-load message.
  }

  try {
    const restartState = await fetchJson("/api/comfy-restart");
    if (restartState.status === "restarting") {
      setRestartButtonsBusy(true);
      beginComfyRestartPolling();
    }
  } catch {
    // Restart controls remain available when the status endpoint is briefly unavailable.
  }

}

initialise();
