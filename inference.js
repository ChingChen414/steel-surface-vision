// A module worker keeps classification off the UI thread. Only model assets are fetched.
let worker, nextId = 0;
const pending = new Map();

function getWorker() {
  if (worker) return worker;
  worker = new Worker(new URL("./model/worker.mjs", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    const task = pending.get(data.id);
    if (!task) return;
    pending.delete(data.id);
    if (data.error) task.reject(new Error(data.error));
    else task.resolve(data.result);
  };
  worker.onerror = () => {
    for (const task of pending.values()) task.reject(new Error("Inference failed to start. Refresh the page or try a current browser."));
    pending.clear();
    worker.terminate();
    worker = undefined;
  };
  return worker;
}

export async function predictImage(image) {
  const width = image.naturalWidth || image.width, height = image.naturalHeight || image.height;
  if (!width || !height) throw new Error("The selected image could not be decoded.");
  if (width * height > 32000000) throw new Error("Please crop the steel surface to 32 megapixels or less.");
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser could not read the image.");
  context.fillStyle = "white";
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0, width, height);
  const rgba = context.getImageData(0, 0, width, height).data;
  canvas.width = canvas.height = 1;
  const runner = getWorker(), id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    try {
      runner.postMessage({ id, rgba, width, height }, [rgba.buffer]);
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}
