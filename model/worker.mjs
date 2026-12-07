import { preparePixels, runClassifier } from "./kernel.mjs";

let cachedModel;
async function loadModel() {
  const config = await fetch(new URL("model.json", import.meta.url), { cache: "no-cache" });
  if (!config.ok) throw new Error("The model configuration could not be loaded. Reload the page and try again.");
  const model = await config.json();
  const response = await fetch(new URL("weights.bin?v=" + model.weightsSHA256, import.meta.url));
  if (!response.ok) throw new Error("The classifier weights are unavailable. Reload the page and try again.");
  const buffer = await response.arrayBuffer();
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", buffer));
  const hex = Array.from(digest, b => b.toString(16).padStart(2, "0")).join("");
  if (hex !== model.weightsSHA256) throw new Error("The model download was incomplete. Reload and try again.");
  return { model, weights: new Float32Array(buffer) };
}

self.onmessage = async ({ data }) => {
  try {
    cachedModel ??= loadModel().catch(error => { cachedModel = null; throw error; });
    const { model, weights } = await cachedModel;
    const pixels = preparePixels(data.rgba, data.width, data.height, model.size);
    self.postMessage({ id: data.id, result: runClassifier(pixels, model, weights) });
  } catch (error) {
    self.postMessage({ id: data.id, error: error.message || String(error) });
  }
};
