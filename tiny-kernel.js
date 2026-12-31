// Loads the SIMD training kernel (tiny-kernel.wasm, built from tiny-kernel.wat) and lays out one
// shared WebAssembly memory holding the model parameters plus each worker's gradients and scratch
// buffers, so the kernel and every worker thread work on the same numbers without copying.
import fs from "node:fs";

const WASM_URL = new URL("./tiny-kernel.wasm", import.meta.url);

export const kernelAvailable = () => fs.existsSync(WASM_URL) && typeof WebAssembly?.Memory === "function";

// Offsets are in floats and 16-byte aligned (SIMD loads).
export function planLayout(model, workers) {
  let off = 0;
  const place = (len) => {
    const at = off;
    off += (len + 3) & ~3;
    return at;
  };
  const keys = Object.keys(model.params);
  const lengths = Object.fromEntries(keys.map((k) => [k, model.params[k].length]));
  const params = Object.fromEntries(keys.map((k) => [k, place(lengths[k])]));
  const inputs = model.C * model.D;
  const scratchLengths = { x: 4 * inputs, h: 4 * model.H, p: 4 * model.V, dh: 4 * model.H, dx: 4 * inputs };
  const perWorker = Array.from({ length: workers }, () => ({
    grads: Object.fromEntries(keys.map((k) => [k, place(lengths[k])])),
    scratch: Object.fromEntries(Object.entries(scratchLengths).map(([k, n]) => [k, place(n)]))
  }));
  return { params, perWorker, lengths, scratchLengths, totalFloats: off };
}

export function createMemory(layout) {
  const pages = Math.ceil((layout.totalFloats * 4) / 65536) + 1;
  return new WebAssembly.Memory({ initial: pages, maximum: pages, shared: true });
}

export function viewsFor(memory, offsets, lengths) {
  return Object.fromEntries(Object.entries(offsets).map(([k, at]) => [k, new Float32Array(memory.buffer, at * 4, lengths[k])]));
}

// Points a model's params, grads and block scratch at the shared memory and turns on the kernel.
export async function attachKernel(model, memory, layout, index) {
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(WASM_URL), { env: { memory } });
  const mine = layout.perWorker[index];
  model.params = viewsFor(memory, layout.params, layout.lengths);
  model.grads = viewsFor(memory, mine.grads, layout.lengths);
  model.blockScratch = {
    ...viewsFor(memory, mine.scratch, layout.scratchLengths),
    ctx: new Uint16Array(4 * model.C),
    tgt: new Uint16Array(4)
  };
  model.kernel = instance.exports;
  return model;
}
