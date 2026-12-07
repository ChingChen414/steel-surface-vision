const $ = (id) => document.getElementById(id);
const classes = {
  crazing: [["龟裂", "钢面上可见网状或分支状的细小裂纹。"], ["Crazing", "Fine branching cracks can form a network on the surface."]],
  inclusion: [["夹杂", "异物夹杂可能呈细长的深色斑痕。"], ["Inclusion", "Embedded material can appear as narrow dark marks."]],
  patches: [["斑块", "局部不规则区域的外观与周围钢面不同。"], ["Patches", "Irregular areas differ in appearance from the surrounding surface."]],
  pitted_surface: [["麻点", "表面可见密集的小凹坑或点状纹理。"], ["Pitted surface", "Small pits can form a dotted surface texture."]],
  "rolled-in_scale": [["轧入氧化皮", "轧制过程中压入表面的氧化皮可能形成粗糙斑痕。"], ["Rolled-in scale", "Oxide pressed into the steel during rolling can leave rough marks."]],
  scratches: [["划痕", "表面可见细长的线状擦痕。"], ["Scratches", "Elongated linear marks can follow the direction of abrasion."]],
};
const copy = {
  title: ["钢材表面缺陷识别", "Steel defect inspection"],
  intro: ["上传一张钢材表面近照，让卷积神经网络识别图中的缺陷类型。", "Upload a close-up of a steel surface to classify the visible defect."],
  local: ["在浏览器中运行", "Runs on your device"],
  input: ["输入图片", "Input image"], upload: ["上传照片", "Upload photo"],
  drop: ["松开以载入图片", "Drop to open image"], formats: ["可拖入 JPG、PNG、WebP · 最大 15 MB", "Drop a JPG, PNG or WebP · up to 15 MB"],
  samples: ["示例图片", "Examples"], sample1: ["照片 A", "Photo A"], sample2: ["照片 B", "Photo B"],
  analyze: ["分析图片", "Analyze image"], working: ["正在分析…", "Analyzing…"], again: ["重新分析", "Analyze again"],
  output: ["识别结果", "Inspection result"], waiting: ["等待分析", "Ready to inspect"],
  waitingDesc: ["选择照片后点击「分析图片」，查看模型对六种缺陷的评分。", "Select a photo and choose Analyze image to see the scores for all six defect types."],
  loadingTitle: ["正在读取纹理特征", "Reading surface features"], loadingDesc: ["模型正在本机处理图片。", "The model is processing the image on this device."],
  topLabel: ["模型首选类别", "Top prediction"], allScores: ["六类模型得分", "Scores across six classes"],
  guide: ["如何拍摄和解读结果", "Photo and score guide"],
  guide1: ["尽量让单一缺陷占据画面主体，并保持对焦清晰。图库中的输入是钢带表面的局部近照。", "Use a focused close-up with one main defect filling the frame. The training images show small regions of a steel strip."],
  guide2: ["分类器会从六个已知类别中选择。高分表示模型偏向该类别；正常钢板、陌生缺陷和同时含多类缺陷的照片需要另行判断。", "The classifier selects among six known defects. A higher score means greater model preference. Healthy steel, unfamiliar defects and photos with multiple defect types require separate assessment."],
  guide3: ["在 X-SDD 留出的 27 张钢带划痕近照中，模型全部识别正确。在独立的 MVTec 金属螺母样本中，23 张带划痕的照片均未被识别为划痕，说明换一种工件仍可能漏判。", "The model recognized scratches in all 27 held-out X-SDD scratch photos. On 23 independent MVTec photos of scratched metal nuts, it missed every scratch. Performance can change on a different part."],
  sources: ["模型、图片与隐私", "Model, images and privacy"],
  privacy: ["照片只在当前浏览器内解码和分析。模型在本地读取像素，刷新页面便会清除本次选择。", "Your photo is decoded and analyzed in this browser. The model reads the pixels locally. Reloading the page clears your selection."],
  sourceCopy: ["模型使用 NEU 钢材缺陷图片和 X-SDD 的部分图片训练。两张示例照片取自 Feng、Gao 和 Luo 的 X-SDD 数据集，保留了原始文件。", "The model was trained on NEU images and a subset of X-SDD. The two sample photos are original files from the X-SDD dataset by Feng, Gao and Luo."],
  credits: ["图片来源与许可", "Photo credits and license"], footer: ["4AI3 · 钢材表面视觉检测项目", "4AI3 · Steel surface inspection project"],
  alt: ["待分析的钢材表面照片", "Steel surface photograph selected for analysis"],
  source: ["X-SDD 示例", "X-SDD example"], badType: ["请选择 JPG、PNG 或 WebP 图片。", "Choose a JPG, PNG or WebP image."],
  badSize: ["图片超过 15 MB，请缩小后再试。", "Choose an image smaller than 15 MB."],
  badPixels: ["图片尺寸超过 3200 万像素，请先裁剪或缩小。", "Crop or resize images larger than 32 megapixels."],
  badFile: ["无法读取这张图片，请尝试其他 JPG、PNG 或 WebP 文件。", "This image could not be decoded. Try another JPG, PNG or WebP."],
  runError: ["模型加载或推理失败。请刷新页面后重试，或换用较新的浏览器。", "The model could not finish this analysis. Reload the page and try again in a current browser."],
};

let language = navigator.language.toLowerCase().startsWith("zh") ? 0 : 1;
try {
  const saved = localStorage.getItem("steel-vision-language");
  if (["0", "1"].includes(saved)) language = Number(saved);
} catch { /* Language switching also works without storage. */ }
const t = (key) => copy[key][language];
let activeImage = null;
let filename = "";
let exampleIndex = null;
let activeUrl = null;
let result = null;
let busy = false;
let loading = false;
let sequence = 0;
let errorKey = null;

function renderScores() {
  if (!result) return;
  const ranked = Object.entries(result.scores).sort((a, b) => b[1] - a[1]);
  const [label, desc] = classes[result.prediction][language];
  $("top-class").textContent = label;
  $("class-desc").textContent = desc;
  const items = ranked.map(([key, score]) => {
    const item = document.createElement("li");
    item.className = "score-row";
    const name = document.createElement("b");
    name.textContent = classes[key][language][0];
    const track = document.createElement("span");
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "fill";
    fill.style.width = (score * 100) + "%";
    track.append(fill);
    const value = document.createElement("output");
    value.textContent = (score * 100).toFixed(2) + "%";
    item.append(name, track, value);
    return item;
  });
  $("scores").replaceChildren(...items);
}

function render() {
  document.documentElement.lang = language === 0 ? "zh-CN" : "en";
  document.title = "Steel Vision · " + t("title");
  for (const el of document.querySelectorAll("[data-i]")) el.textContent = t(el.dataset.i);
  $("preview").alt = t("alt");
  $("en").setAttribute("aria-pressed", String(language === 1));
  $("zh").setAttribute("aria-pressed", String(language === 0));
  $("analyze").disabled = busy || loading || !activeImage;
  $("analyze-label").textContent = t(busy ? "working" : result ? "again" : "analyze");
  $("source-name").textContent = exampleIndex === null ? filename : t("source") + " · " + filename;
  $("error").hidden = !errorKey;
  $("error").textContent = errorKey ? t(errorKey) : "";
  $("waiting").hidden = Boolean(result);
  $("results").hidden = !result;
  $("waiting-title").textContent = t(busy ? "loadingTitle" : "waiting");
  $("waiting-desc").textContent = t(busy ? "loadingDesc" : "waitingDesc");
  document.querySelector(".output-panel").setAttribute("aria-busy", String(busy));
  for (const sample of document.querySelectorAll("[data-sample]")) sample.setAttribute("aria-pressed", String(Number(sample.dataset.sample) === exampleIndex));
  renderScores();
}

function switchLanguage(next) {
  language = next;
  try { localStorage.setItem("steel-vision-language", String(next)); } catch { /* Optional. */ }
  render();
}

async function loadImage(url, name, sample = null, isObjectUrl = false) {
  const revision = ++sequence;
  let keepUrl = false;
  loading = true;
  errorKey = null;
  busy = false;
  render();
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    if (revision !== sequence) return;
    if (image.naturalWidth * image.naturalHeight > 32_000_000) throw new Error("badPixels");
    if (activeUrl) URL.revokeObjectURL(activeUrl);
    activeUrl = isObjectUrl ? url : null;
    keepUrl = isObjectUrl;
    activeImage = image;
    filename = name;
    exampleIndex = sample;
    result = null;
    $("preview").src = image.src;
    $("dims").textContent = image.naturalWidth + " × " + image.naturalHeight + " px";
    $("announce").textContent = name;
  } catch (ex) {
    if (revision === sequence) errorKey = ex.message === "badPixels" ? "badPixels" : "badFile";
  } finally {
    if (isObjectUrl && !keepUrl) URL.revokeObjectURL(url);
    if (revision === sequence) { loading = false; render(); }
  }
}

function chooseFile(file) {
  if (!file) return;
  const types = ["image/jpeg", "image/png", "image/webp"];
  if (!(types.includes(file.type.toLowerCase()) || (!file.type && /\.(jpg|jpeg|png|webp)$/i.test(file.name)))) {
    errorKey = "badType"; render(); return;
  }
  if (file.size > 15_000_000) { errorKey = "badSize"; render(); return; }
  loadImage(URL.createObjectURL(file), file.name, null, true);
}

function chooseSample(index) {
  const name = ["4001.jpg", "1001.jpg"][index];
  loadImage("./assets/" + name, name, index);
}

async function run() {
  if (!activeImage || loading || busy) return;
  const revision = sequence;
  busy = true; result = null; errorKey = null;
  render();
  await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  try {
    const {predictImage} = await import("./inference.js");
    const response = await predictImage(activeImage);
    if (revision !== sequence) return;
    if (!response || !Object.hasOwn(classes, response.prediction) ||
        Object.keys(response.scores).length !== 6 ||
        !Object.keys(classes).every(k => Number.isFinite(response.scores[k]) && response.scores[k] >= 0 && response.scores[k] <= 1)) {
      throw new Error("Invalid inference result");
    }
    result = response;
    $("announce").textContent = t("topLabel") + " · " + classes[result.prediction][language][0];
  } catch (ex) {
    if (revision === sequence) errorKey = "runError";
    console.error("Image classification failed", ex);
  } finally {
    if (revision === sequence) { busy = false; render(); }
  }
}

$("pick").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", e => { chooseFile(e.target.files[0]); e.target.value = ""; });
$("analyze").addEventListener("click", run);
$("zh").addEventListener("click", () => switchLanguage(0));
$("en").addEventListener("click", () => switchLanguage(1));
for (const sample of document.querySelectorAll("[data-sample]")) sample.addEventListener("click", () => chooseSample(Number(sample.dataset.sample)));
for (const event of ["dragenter", "dragover"]) $("drop").addEventListener(event, e => { e.preventDefault(); $("drop").classList.add("drag"); });
$("drop").addEventListener("dragleave", () => $("drop").classList.remove("drag"));
$("drop").addEventListener("drop", e => { e.preventDefault(); $("drop").classList.remove("drag"); chooseFile(e.dataTransfer.files[0]); });
render();
chooseSample(0);
