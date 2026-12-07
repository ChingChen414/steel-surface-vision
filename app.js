import { predictImage } from "./inference.js";

const el = id => document.getElementById(id);
const samples = Array.from(document.querySelectorAll("[data-sample]"));
const classNames = {
  crazing: "Crazing",
  inclusion: "Inclusion",
  patches: "Patches",
  pitted_surface: "Pitted surface",
  "rolled-in_scale": "Rolled-in scale",
  scratches: "Scratches",
  finishing_roll_printing: "Finishing roll imprint",
  iron_sheet_ash: "Iron sheet ash",
  oxide_scale_plate_system: "Plate-system oxide scale",
  oxide_scale_temperature_system: "Temperature-system oxide scale",
  red_iron: "Red iron scale",
};

let selection;
let revision = 0;
let working = false;

function reportError(message) {
  el("error").textContent = message;
  el("error").hidden = !message;
}

function waiting(title, message) {
  el("results").hidden = true;
  el("waiting").hidden = false;
  el("waiting-title").textContent = title;
  el("waiting-desc").textContent = message;
}

function clearSelection() {
  revision++;
  if (selection?.objectUrl) URL.revokeObjectURL(selection.objectUrl);
  selection = null;
  working = false;
  el("analyze").disabled = true;
  el("analyze").textContent = "Classify image";
  el("preview").hidden = true;
  el("preview").removeAttribute("src");
  el("preview-empty").hidden = false;
  el("source-name").textContent = "No image selected";
  el("dims").textContent = "";
  el("announce").textContent = "";
  samples.forEach(button => button.setAttribute("aria-pressed", "false"));
  waiting("Ready to classify", "Choose an image to begin.");
  reportError("");
}

async function selectImage(url, filename, sample, objectUrl = null) {
  clearSelection();
  const current = revision;
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (current !== revision) return;
    if (image.naturalWidth * image.naturalHeight > 32_000_000) {
      reportError("This image is larger than 32 megapixels. Crop or resize it and try again.");
      return;
    }
    selection = { image, objectUrl };
    el("preview").src = url;
    el("preview").hidden = false;
    el("preview-empty").hidden = true;
    el("source-name").textContent = sample ? "X-SDD sample · " + filename : filename;
    el("dims").textContent = image.naturalWidth + " × " + image.naturalHeight + " px";
    el("analyze").disabled = false;
    sample?.setAttribute("aria-pressed", "true");
    waiting("Ready to classify", "Choose Classify image to see the model’s prediction and scores.");
    el("announce").textContent = filename + " is ready.";
  } catch {
    if (current === revision) reportError("This image could not be opened. Try another JPG, PNG or WebP.");
  } finally {
    if (objectUrl && selection?.objectUrl !== objectUrl) URL.revokeObjectURL(objectUrl);
  }
}

function chooseFile(file) {
  if (!file) return;
  const allowed = ["image/jpeg", "image/png", "image/webp"];
  if (!allowed.includes(file.type.toLowerCase()) && (file.type || !/\.(jpe?g|png|webp)$/i.test(file.name))) {
    clearSelection();
    reportError("Choose a JPG, PNG or WebP image.");
    return;
  }
  if (file.size > 15_000_000) {
    clearSelection();
    reportError("Choose an image of 15 MB or less.");
    return;
  }
  const url = URL.createObjectURL(file);
  selectImage(url, file.name, null, url);
}

function showResult(result) {
  const scores = Object.entries(result.scores);
  if (!Object.hasOwn(classNames, result.prediction) || scores.length !== Object.keys(classNames).length ||
      !scores.every(([key, score]) => Object.hasOwn(classNames, key) && Number.isFinite(score) && score >= 0 && score <= 1)) {
    throw new Error("Unexpected model output. Reload the page and try again.");
  }
  const percentage = score => (100 * score).toFixed(2) + "%";
  const rows = scores.sort((a, b) => b[1] - a[1]).map(([key, score]) => {
    const row = document.createElement("li");
    row.className = "score-row";
    const label = document.createElement("span");
    label.textContent = classNames[key];
    const track = document.createElement("span");
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = percentage(score);
    track.append(fill);
    const value = document.createElement("output");
    value.textContent = percentage(score);
    row.append(label, track, value);
    return row;
  });
  el("scores").replaceChildren(...rows);
  el("top-class").textContent = classNames[result.prediction];
  el("top-score").textContent = percentage(result.scores[result.prediction]);
  el("waiting").hidden = true;
  el("results").hidden = false;
  el("announce").textContent = "Top prediction: " + classNames[result.prediction] + ".";
}

async function classify() {
  if (!selection || working) return;
  const current = revision;
  working = true;
  el("analyze").disabled = true;
  el("analyze").textContent = "Classifying…";
  waiting("Classifying image…", "The model is processing the photo in your browser.");
  reportError("");
  try {
    const result = await predictImage(selection.image);
    if (current === revision) showResult(result);
  } catch (error) {
    if (current === revision) {
      waiting("Analysis incomplete", "Choose Classify image to try again.");
      reportError(error.message || "The model could not finish this analysis.");
    }
  } finally {
    if (current === revision) {
      working = false;
      el("analyze").disabled = false;
      el("analyze").textContent = "Classify image";
    }
  }
}

el("pick").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", event => {
  chooseFile(event.target.files[0]);
  event.target.value = "";
});
el("analyze").addEventListener("click", classify);
for (const sample of samples) {
  sample.addEventListener("click", () => selectImage(sample.querySelector("img").src, sample.dataset.name, sample));
}
for (const name of ["dragenter", "dragover"]) {
  el("drop").addEventListener(name, event => {
    event.preventDefault();
    el("drop").classList.add("drag");
  });
}
el("drop").addEventListener("dragleave", () => el("drop").classList.remove("drag"));
el("drop").addEventListener("drop", event => {
  event.preventDefault();
  el("drop").classList.remove("drag");
  chooseFile(event.dataTransfer.files[0]);
});
samples[0].click();
