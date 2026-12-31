// Worker thread for train-tiny.js: computes gradients for its share of each minibatch.
// Parameters, gradients and training token ids all live in shared memory, so nothing is copied per step.
// With the SIMD kernel, everything is in one shared WebAssembly memory (see tiny-kernel.js).
import { parentPort, workerData } from "node:worker_threads";
import { TinyCharModel } from "./tiny-model.js";
import { attachKernel } from "./tiny-kernel.js";

const { vocab, config, ids } = workerData;
const model = new TinyCharModel({ vocab, ...config });
model.initTraining();
const trainIds = new Uint16Array(ids);
const ready = workerData.memory
  ? attachKernel(model, workerData.memory, workerData.layout, workerData.index)
  : Promise.resolve().then(() => {
      for (const key of Object.keys(model.params)) {
        model.params[key] = new Float32Array(workerData.params[key]);
        model.grads[key] = new Float32Array(workerData.grads[key]);
      }
    });

parentPort.on("message", async ({ count, scale }) => {
  await ready;
  for (const arr of Object.values(model.grads)) arr.fill(0);
  parentPort.postMessage(model.accumulate(trainIds, count, scale));
});
