const byId = (id) => document.getElementById(id);
const state = { files: [], selected: null, checkpoint: false, analyzing: false, uploading: false };
const writeHeaders = { "X-FetalNet-Request": "1" };
let noticeTimer;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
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

async function request(path, options) {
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

function route() {
  const library = location.hash === "#library";
  byId("workspace").hidden = library;
  byId("library").hidden = !library;
  byId("crumb").textContent = library ? "Data library" : "Scan workspace";
  document.title = byId("crumb").textContent + " · FetalNet";
  for (const page of ["workspace", "library"]) {
    const link = byId("nav-" + page);
    if ((page === "library") === library) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
}

function syncAnalysisButton() {
  byId("analyze").disabled = !state.selected || !state.checkpoint || state.analyzing || state.uploading;
  byId("analyze").replaceChildren(state.analyzing ? "Analyzing…" : "Run analysis", icon("arrow"));
}

const defaultCheckpointHelp = byId("checkpoint-help").innerHTML;
async function checkModel() {
  byId("refresh-model").disabled = true;
  const badge = byId("model-badge");
  try {
    const data = await request("/api/status");
    state.checkpoint = data.checkpoint_available;
    badge.lastElementChild.textContent = state.checkpoint ? "Checkpoint available" : "Checkpoint needed";
    if (state.checkpoint) {
      byId("checkpoint-help").textContent = "A checkpoint is available on the server. Select an image to run analysis.";
    } else {
      byId("checkpoint-help").innerHTML = defaultCheckpointHelp;
    }
  } catch {
    state.checkpoint = false;
    badge.lastElementChild.textContent = "Status unavailable";
    notify("Could not check checkpoint status. Try again.", true);
  } finally {
    badge.classList.toggle("ready", state.checkpoint);
    byId("refresh-model").disabled = false;
    syncAnalysisButton();
  }
}

function fileUrl(file, view) {
  return "/api/files/" + file.id + "/" + view;
}

function resetResults() {
  byId("analysis-results").hidden = true;
  byId("analysis-results").replaceChildren();
  byId("result-empty").hidden = false;
  byId("result-title").textContent = "No analysis yet";
  byId("result-help").textContent = state.selected ? "Run analysis with a trained checkpoint." : "Select an ultrasound image to get started.";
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

function makeFileRow(file) {
  const row = element("li");
  const tile = element("span", "", "tile");
  tile.append(icon(file.kind === "image" ? "image" : "file"));
  const name = element("div", "", "file-title");
  const size = file.size >= 1024 * 1024 ? (file.size / (1024 * 1024)).toFixed(1) + " MB" : Math.max(1, Math.round(file.size / 1024)) + " KB";
  name.append(element("strong", file.name), element("small", (file.kind === "image" ? "Image" : "CSV") + " · " + size));
  const actions = element("div", "", "file-actions");
  if (file.kind === "image") {
    const open = element("button", "Use in workspace", "button primary");
    open.addEventListener("click", () => selectFile(file));
    actions.append(open);
  }
  const download = element("a", "Download", "button secondary");
  download.href = fileUrl(file, "download");
  const remove = element("button", "Delete", "button secondary");
  remove.addEventListener("click", () => {
    const dialog = byId("delete-dialog");
    byId("delete-name").textContent = file.name + " will be removed from the library.";
    dialog.returnValue = "";
    dialog.showModal();
    dialog.addEventListener("close", () => {
      if (dialog.returnValue === "delete") deleteFile(file);
    }, { once: true });
  });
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
  } catch {
    notify("Could not load the data library. Refresh to retry.", true);
  }
}

async function deleteFile(file) {
  try {
    await request("/api/files/" + file.id, { method: "DELETE", headers: writeHeaders });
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
        method: "POST", headers: writeHeaders, body: file,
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
  const details = element("details");
  const image = element("img");
  image.src = url;
  image.alt = title;
  details.append(element("summary", title), image);
  return details;
}

function showResults(result) {
  const target = byId("analysis-results");
  target.replaceChildren(element("h2", "Class probabilities"), element("p", "Model: " + result.model));
  for (const item of result.classes) {
    const row = element("div", "", "score");
    const bar = element("progress");
    bar.max = 1;
    bar.value = item.probability;
    bar.setAttribute("aria-label", item.label + " probability");
    row.append(element("span", item.label), element("strong", (item.probability * 100).toFixed(1) + "%"), bar);
    target.append(row);
  }
  target.append(resultImage("Model input (" + result.image_size + " × " + result.image_size + ")", result.input));
  if (result.gradcam) target.append(resultImage("Grad-CAM · " + result.classes[0].label, result.gradcam));
  if (result.contour_found) target.append(resultImage("Illustrative contour", result.contour));
  else if (result.contour) target.append(element("p", "No contour was produced."));
  target.append(element("p", "Probabilities and overlays are experimental research outputs."));
  target.hidden = false;
  byId("result-empty").hidden = true;
}

async function runAnalysis() {
  const file = state.selected;
  if (!file || !state.checkpoint || state.analyzing) return;
  state.analyzing = true;
  resetResults();
  byId("result-title").textContent = "Analysis in progress";
  byId("result-help").textContent = "Processing the selected image.";
  syncAnalysisButton();
  try {
    const result = await request(fileUrl(file, "analyze") + "?contour=" + Number(byId("contour").checked), {
      method: "POST", headers: writeHeaders,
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

window.addEventListener("hashchange", route);
byId("search-files").addEventListener("input", renderLibrary);
byId("refresh-model").addEventListener("click", checkModel);
byId("analyze").addEventListener("click", runAnalysis);
bindUpload("scan-input", ["scan-browse", "change-image"], "scan-drop", true);
bindUpload("library-input", ["library-browse"], "library-drop", false);
route();
renderLibrary();
fetchFiles();
checkModel();
