// Portable float32 implementation of the evaluation-only SteelCNN used in vision.py.
// Tensor order is channels, height, width; convolution weights are out, in, y, x.
// Interpolate with the same antialiasing triangle as PIL's grayscale BILINEAR resize.
function taps(source, target) {
  const scale = source / target;
  const radius = Math.max(1, scale);
  const precision = 2 ** 22;
  return Array.from({ length: target }, (_, index) => {
    const center = (index + 0.5) * scale;
    const start = Math.max(0, Math.floor(center - radius + 0.5));
    const end = Math.min(source, Math.floor(center + radius + 0.5));
    const coefficients = [];
    let total = 0;
    for (let i = start; i < end; i++) {
      const value = Math.max(0, 1 - Math.abs((i + 0.5 - center) / radius));
      total += value;
      coefficients.push(value);
    }
    return { start, coefficients: coefficients.map(value => Math.round(value * precision / total)) };
  });
}

export function preparePixels(rgba, width, height, size) {
  if (width < 1 || height < 1 || rgba.length !== width * height * 4) {
    throw new Error("Could not read this image's pixels.");
  }
  const xtaps = taps(width, size), ytaps = taps(height, size);
  const intermediate = new Uint8Array(height * size), grayLine = new Uint8Array(width);
  const precision = 2 ** 22;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const k = (y * width + x) * 4;
      grayLine[x] = Math.floor((19595 * rgba[k] + 38470 * rgba[k + 1] + 7471 * rgba[k + 2] + 32768) / 65536);
    }
    for (let x = 0; x < size; x++) {
      const { start, coefficients } = xtaps[x];
      let sum = 0;
      for (let i = 0; i < coefficients.length; i++) sum += grayLine[start + i] * coefficients[i];
      intermediate[y * size + x] = Math.min(255, Math.round(sum / precision));
    }
  }
  const pixels = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const { start, coefficients } = ytaps[y];
    for (let x = 0; x < size; x++) {
      let sum = 0;
      for (let i = 0; i < coefficients.length; i++) sum += intermediate[(start + i) * size + x] * coefficients[i];
      pixels[y * size + x] = Math.fround(Math.min(255, Math.round(sum / precision)) / 127.5) - 1;
    }
  }
  return pixels;
}

function convolution(input, size, layer, weights) {
  const side = size + 2, plane = size * size, paddedPlane = side * side;
  const padded = new Float32Array(layer.inChannels * paddedPlane);
  for (let c = 0; c < layer.inChannels; c++) {
    for (let y = 0; y < size; y++) {
      const src = c * plane + y * size;
      padded.set(input.subarray(src, src + size), c * paddedPlane + (y + 1) * side + 1);
    }
  }
  const out = new Float32Array(plane * layer.outChannels);
  for (let oc = 0; oc < layer.outChannels; oc++) {
    const origin = oc * plane;
    out.fill(weights[layer.bias.offset + oc], origin, origin + plane);
    for (let ic = 0; ic < layer.inChannels; ic++) {
      const w = layer.weight.offset + (oc * layer.inChannels + ic) * 9;
      const a = weights[w], b = weights[w + 1], c = weights[w + 2];
      const d = weights[w + 3], e = weights[w + 4], f = weights[w + 5];
      const g = weights[w + 6], h = weights[w + 7], i = weights[w + 8];
      for (let y = 0; y < size; y++) {
        let pos = ic * paddedPlane + y * side, dst = origin + y * size;
        for (let x = 0; x < size; x++, pos++, dst++) {
          out[dst] += a * padded[pos] + b * padded[pos + 1] + c * padded[pos + 2]
                    + d * padded[pos + side] + e * padded[pos + side + 1] + f * padded[pos + side + 2]
                    + g * padded[pos + 2 * side] + h * padded[pos + 2 * side + 1] + i * padded[pos + 2 * side + 2];
        }
      }
    }
  }
  if (!layer.pool) {
    for (let k = 0; k < out.length; k++) out[k] = Math.max(0, out[k]);
    return out;
  }
  const half = size / 2, pooled = new Float32Array(layer.outChannels * half * half);
  for (let oc = 0; oc < layer.outChannels; oc++) {
    for (let y = 0; y < half; y++) {
      for (let x = 0; x < half; x++) {
        const k = oc * plane + y * 2 * size + x * 2;
        pooled[(oc * half + y) * half + x] = Math.max(0, out[k], out[k + 1], out[k + size], out[k + size + 1]);
      }
    }
  }
  return pooled;
}

export function runClassifier(pixels, model, weights) {
  if (model.format !== "steel-cnn-f32-v1") throw new Error("Incompatible model file.");
  let tensor = pixels, size = model.size;
  for (const layer of model.layers) {
    tensor = convolution(tensor, size, layer, weights);
    if (layer.pool) size /= 2;
  }
  const channels = model.layers[model.layers.length - 1].outChannels;
  const vector = new Float32Array(channels * 5), half = size / 2;
  for (let c = 0; c < channels; c++) {
    const sums = [0, 0, 0, 0];
    let peak = -Infinity;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const v = tensor[(c * size + y) * size + x];
        sums[(y >= half ? 2 : 0) + (x >= half ? 1 : 0)] += v;
        peak = Math.max(peak, v);
      }
    }
    for (let i = 0; i < 4; i++) vector[c * 4 + i] = sums[i] / (half * half);
    vector[4 * channels + c] = peak;
  }
  const logits = model.labels.map((_, i) => {
    const offset = model.linear.weight.offset + i * vector.length;
    let sum = weights[model.linear.bias.offset + i];
    for (let k = 0; k < vector.length; k++) sum += weights[offset + k] * vector[k];
    return sum;
  });
  const peak = Math.max(...logits), exp = logits.map(v => Math.exp(v - peak));
  const total = exp.reduce((sum, v) => sum + v, 0);
  return {
    prediction: model.labels[logits.indexOf(peak)],
    scores: Object.fromEntries(model.labels.map((label, i) => [label, exp[i] / total])),
  };
}
