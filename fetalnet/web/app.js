const byId = (id) => document.getElementById(id);
const state = {
  files: [],
  selected: null,
  checkpoint: false,
  analyzing: false,
  uploading: false,
};
let noticeTimer;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + name);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function writeHeaders(json = false) {
  const headers = { "X-FetalNet-Request": "1" };
  if (json) headers["Content-Type"] = "application/json";
  return headers;
}

async function request(path, options = {}) {
  const response = await fetch(path, options);
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function notify(message, error = false) {
  clearTimeout(noticeTimer);
  const notice = byId("notice");
  notice.textContent = message;
  notice.classList.toggle("error", error);
  notice.hidden = false;
  if (!error) noticeTimer = setTimeout(() => { notice.hidden = true; }, 3800);
}

async function initialize() {
  route();
  await Promise.all([fetchFiles(), checkModel()]);
  if (location.hash === "#history") await loadUserHistory();
}

function route() {
  const page = location.hash.slice(1);
  const activePage = ["workspace", "library", "history"].includes(page) ? page : "workspace";
  if (activePage !== page) location.hash = activePage;
  for (const id of ["workspace", "library", "history"]) {
    byId(id).hidden = id !== activePage;
  }
  const names = {
    workspace: "Scan workspace",
    library: "Data library",
    history: "Analysis history",
  };
  byId("crumb").textContent = names[activePage];
  document.title = names[activePage] + " · FetalNet";
  for (const id of ["workspace", "library", "history"]) {
    const link = byId("nav-" + id);
    if (!link) continue;
    if (id === activePage) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

function routeChanged() {
  route();
  if (location.hash === "#history") loadUserHistory();
}

function syncAnalysisButton() {
  byId("analyze").disabled = !state.selected || !state.checkpoint || state.analyzing || state.uploading;
  byId("analyze").replaceChildren(state.analyzing ? "Analyzing…" : "Run analysis", icon("arrow"));
}

async function checkModel() {
  const badge = byId("model-badge");
  try {
    const data = await request("/api/status");
    state.checkpoint = data.checkpoint_available;
    badge.lastElementChild.textContent = state.checkpoint
      ? "Checkpoint available · " + data.checkpoint_name
      : "Checkpoint needed";
  } catch {
    state.checkpoint = false;
    badge.lastElementChild.textContent = "Status unavailable";
  } finally {
    badge.classList.toggle("ready", state.checkpoint);
    syncAnalysisButton();
  }
}

function fileUrl(file, view) {
  return "/api/files/" + encodeURIComponent(file.id) + "/" + view;
}

function resetResults() {
  byId("analysis-results").hidden = true;
  byId("analysis-results").replaceChildren();
  byId("result-empty").hidden = false;
  if (!state.selected) {
    byId("result-title").textContent = "Ready when you are";
    byId("result-help").textContent = "Choose an image to see the model's class scores.";
  } else if (!state.checkpoint) {
    byId("result-title").textContent = "Checkpoint required";
    byId("result-help").textContent = "Configure a trained checkpoint before starting the server.";
  } else {
    byId("result-title").textContent = "Ready to analyze";
    byId("result-help").textContent = "Run analysis to view the model's class scores.";
  }
}

function selectFile(file) {
  state.selected = file;
  byId("scan-preview").hidden = !file;
  byId("scan-drop").hidden = !!file;
  if (file) {
    byId("scan-image").src = fileUrl(file, "preview");
    byId("scan-name").textContent = file.name;
    location.hash = "workspace";
  } else {
    byId("scan-image").removeAttribute("src");
  }
  resetResults();
  syncAnalysisButton();
}

function formatBytes(size) {
  return size >= 1024 * 1024
    ? (size / (1024 * 1024)).toFixed(1) + " MB"
    : Math.max(1, Math.round(size / 1024)) + " KB";
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value.includes("T") ? value : value.replace(" ", "T") + "Z");
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function makeFileRow(file) {
  const row = element("li");
  const tile = element("span", "", "tile");
  tile.append(icon(file.kind === "image" ? "image" : "file"));
  const name = element("div", "", "file-title");
  name.append(element("strong", file.name), element("small", (file.kind === "image" ? "Image" : "CSV") + " · " + formatBytes(file.size)));
  const actions = element("div", "", "file-actions");
  if (file.kind === "image") {
    const open = element("button", "Use in workspace", "button primary");
    open.addEventListener("click", () => selectFile(file));
    actions.append(open);
  }
  const download = element("a", "Download", "button secondary");
  download.href = fileUrl(file, "download");
  const remove = element("button", "Delete", "button secondary");
  remove.addEventListener("click", () => confirmDelete(file.name, () => deleteFile(file)));
  actions.append(download, remove);
  row.append(tile, name, actions);
  return row;
}

function renderLibrary() {
  const search = byId("search-files").value.trim().toLowerCase();
  const files = state.files.filter((file) => file.name.toLowerCase().includes(search));
  byId("file-count").textContent = files.length + (files.length === 1 ? " file" : " files");
  byId("nav-count").textContent = state.files.length;
  byId("nav-count").hidden = !state.files.length;
  byId("file-list").replaceChildren(...files.map(makeFileRow));
  const empty = byId("library-empty");
  empty.hidden = !!files.length;
  empty.querySelector("strong").textContent = search ? "No matching files" : "No files yet";
  empty.lastElementChild.textContent = search ? "Try a different filename." : "Upload images or UTF-8 CSV files up to 16 MB each.";
}

async function fetchFiles() {
  try {
    state.files = await request("/api/files");
    renderLibrary();
  } catch (error) {
    notify("Could not load the data library: " + error.message, true);
  }
}

function confirmDelete(name, onDelete) {
  const dialog = byId("delete-dialog");
  byId("delete-name").textContent = name + " will be removed from the library.";
  dialog.returnValue = "";
  dialog.showModal();
  dialog.addEventListener("close", () => {
    if (dialog.returnValue === "delete") onDelete();
  }, { once: true });
}

async function deleteFile(file) {
  try {
    await request("/api/files/" + encodeURIComponent(file.id), {
      method: "DELETE", headers: writeHeaders(),
    });
    state.files = state.files.filter(({ id }) => id !== file.id);
    if (state.selected?.id === file.id) selectFile(null);
    renderLibrary();
    notify("File deleted.");
  } catch (error) {
    notify(error.message, true);
  }
}

async function uploadFiles(files, scanOnly) {
  if (!files.length || state.uploading) return;
  state.uploading = true;
  syncAnalysisButton();
  const rejected = [];
  let added = 0;
  let selectedScan = null;
  notify("Uploading…");
  for (const file of files) {
    try {
      if (scanOnly && !/\.(png|jpe?g|bmp|tiff?|webp)$/i.test(file.name)) {
        throw new Error("Choose a supported image.");
      }
      const stored = await request("/api/files?" + new URLSearchParams({ name: file.name }), {
        method: "POST", headers: writeHeaders(), body: file,
      });
      state.files.unshift(stored);
      if (scanOnly) selectedScan = stored;
      added += 1;
    } catch (error) {
      rejected.push(file.name + " · " + error.message);
    }
  }
  state.uploading = false;
  if (selectedScan) selectFile(selectedScan);
  renderLibrary();
  syncAnalysisButton();
  const success = added ? (added === 1 ? "1 file uploaded. " : added + " files uploaded. ") : "";
  notify(success + rejected.join(" "), !!rejected.length);
}

function bindUpload(inputId, buttons, dropId, scanOnly) {
  const input = byId(inputId);
  for (const button of buttons) byId(button).addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = "";
    uploadFiles(files, scanOnly);
  });
  const drop = byId(dropId);
  drop.addEventListener("dragover", (event) => {
    event.preventDefault();
    drop.classList.add("dragging");
  });
  drop.addEventListener("dragleave", (event) => {
    if (!drop.contains(event.relatedTarget)) drop.classList.remove("dragging");
  });
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("dragging");
    const files = [...event.dataTransfer.files];
    if (scanOnly && files.length > 1) {
      notify("Choose one image for analysis. Use the library to upload multiple files.", true);
      return;
    }
    uploadFiles(files, scanOnly);
  });
}

function resultImage(title, url) {
  const details = element("details", "", "result-visual");
  const image = element("img");
  image.src = url;
  image.alt = title;
  details.append(element("summary", title), image);
  return details;
}

function showResults(result) {
  const target = byId("analysis-results");
  const classes = [...result.classes].sort((a, b) => b.probability - a.probability);
  const topClass = classes[0];
  const summary = element("div", "", "result-summary");
  const summaryText = element("div");
  summaryText.append(
    element("span", "Highest model score", "result-summary-label"),
    element("strong", topClass.label, "result-summary-name"),
    element("span", "Model: " + result.model, "result-summary-model"),
  );
  summary.append(summaryText, element("strong", (topClass.probability * 100).toFixed(1) + "%", "result-summary-value"));

  const scoreHeading = element("div", "", "score-heading");
  scoreHeading.append(element("h3", "Scores by class"), element("span", "Ordered from highest to lowest"));
  const scoreList = element("div");
  for (const [index, item] of classes.entries()) {
    const probability = Math.min(1, Math.max(0, item.probability));
    const row = element("div", "", "score");
    const label = element("span", "", "score-label");
    label.append(element("span", item.label));
    if (index === 0) label.append(element("span", "Top score", "score-rank"));
    const track = element("div", "", "score-track");
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", item.label + " model score");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", (probability * 100).toFixed(1));
    const fill = element("span", "", "score-fill");
    fill.style.width = (probability * 100) + "%";
    track.append(fill);
    row.append(label, element("strong", (probability * 100).toFixed(1) + "%", "score-value"), track);
    scoreList.append(row);
  }
  const scores = element("section", "", "score-section");
  scores.append(scoreHeading, scoreList);
  const note = element(
    "p",
    "Percentages show how the model distributes scores across its configured classes. They are not calibrated confidence estimates or a diagnosis.",
    "score-note",
  );
  const visuals = element("section", "", "result-visuals");
  visuals.append(resultImage("Model input · " + result.image_size + " × " + result.image_size, result.input));
  if (result.gradcam) visuals.append(resultImage("Grad-CAM · " + topClass.label, result.gradcam));
  if (result.contour_found) visuals.append(resultImage("Illustrative contour", result.contour));
  else if (result.contour) visuals.append(element("p", "No contour was produced.", "visual-note"));
  target.replaceChildren(summary, scores, note, visuals);
  target.hidden = false;
  byId("result-empty").hidden = true;
}

async function runAnalysis() {
  const file = state.selected;
  if (!file || !state.checkpoint || state.analyzing) return;
  state.analyzing = true;
  resetResults();
  byId("result-title").textContent = "Analysis in progress";
  byId("result-help").textContent = "Processing the selected image. This may take a moment.";
  syncAnalysisButton();
  try {
    const result = await request(fileUrl(file, "analyze") + "?contour=" + Number(byId("contour").checked), {
      method: "POST", headers: writeHeaders(),
    });
    if (state.selected?.id === file.id) showResults(result);
  } catch (error) {
    if (state.selected?.id === file.id) {
      byId("result-title").textContent = "Analysis unavailable";
      byId("result-help").textContent = error.message;
    }
  } finally {
    state.analyzing = false;
    syncAnalysisButton();
  }
}

function tableCell(row, value, className) {
  const cell = element("td", value === null || value === undefined ? "—" : String(value));
  if (className) cell.className = className;
  row.append(cell);
  return cell;
}

function emptyTableRow(tbody, columns, message) {
  if (tbody.children.length) return;
  const row = element("tr");
  const cell = element("td", message);
  cell.colSpan = columns;
  cell.className = "table-empty-cell";
  row.append(cell);
  tbody.append(row);
}

async function loadUserHistory() {
  try {
    const records = await request("/api/history");
    const body = byId("history-rows");
    body.replaceChildren();
    for (const record of records) {
      const row = element("tr");
      tableCell(row, formatDate(record.created_at));
      tableCell(row, record.file_name);
      tableCell(row, record.model);
      tableCell(row, record.top_class);
      tableCell(row, (record.top_score * 100).toFixed(1) + "%");
      body.append(row);
    }
    byId("history-empty").hidden = records.length > 0;
  } catch (error) {
    notify("Could not load analysis history: " + error.message, true);
  }
}

window.addEventListener("hashchange", routeChanged);
byId("search-files").addEventListener("input", renderLibrary);
byId("analyze").addEventListener("click", runAnalysis);
bindUpload("scan-input", ["scan-browse", "change-image"], "scan-drop", true);
bindUpload("library-input", ["library-browse"], "library-drop", false);
initialize();
