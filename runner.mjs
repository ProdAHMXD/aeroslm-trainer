// Cloud trainer (GitHub Actions). Each run trains one AeroSLM model, taking turns: the code model and the
// main chat model. Checkpoints go to the private repo CHECKPOINT_REPO: the latest copy (which the hosting
// laptop downloads) plus every version under versions/, until the account's private storage reaches
// KEEP_UNTIL_GB (default 60 of the free 100 GB, so 40 GB always stay free).
import fs from "node:fs";
import { spawn } from "node:child_process";
import { downloadFile, uploadFiles } from "@huggingface/hub";

const credentials = { accessToken: process.env.HF_TOKEN };
const repo = { type: "model", name: process.env.CHECKPOINT_REPO || "AeroSLM/aeroslm-checkpoints" };
const owner = repo.name.split("/")[0];
const MINUTES = Number(process.env.ROUND_MINUTES || 320);
const UPLOAD_EVERY_MS = Number(process.env.UPLOAD_MINUTES || 60) * 60_000;
const KEEP_UNTIL_BYTES = Number(process.env.KEEP_UNTIL_GB || 60) * 1e9;
const COMMON = ["--batch", "128", "--workers", "4"];

const MODELS = {
  code: {
    file: "aero-slm-code.json", status: "status.json", versions: "versions/code",
    data: ["data/code/sample.txt", "data/code/rust-apps.txt"],
    args: ["--code-mb", "80", "--crawled", "0", "--nemotron-mb", "0", "--openfrontier-rows", "0", "--structured", "0", "--fineweb-mb", "0", "--dict-chunks", "0"],
  },
  chat: {
    file: "chat/aero-tiny-model.json", status: "chat/status.json", versions: "versions/chat",
    data: ["data/nemotron/chat.txt", "data/nemotron/safety.txt", "data/nemotron/science.txt", "data/openfrontier/default.txt",
      "data/nemotron-structured/documents.txt", "data/nemotron-structured/holdout.txt", "data/fineweb/sample.txt", "aero-knowledge.sqlite"],
    args: ["--dict-chunks", "0", "--fineweb-mb", "60"],
  },
};
const names = Object.keys(MODELS);
const which = process.env.MODEL && MODELS[process.env.MODEL] ? process.env.MODEL : names[Number(process.env.GITHUB_RUN_NUMBER || 0) % names.length];
const M = MODELS[which];
const LOCAL = "/tmp/work/model.json";
const log = (line) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${line}`);

async function getFile(p) {
  const blob = await downloadFile({ repo, path: p, credentials });
  if (!blob) throw new Error(`Missing ${p} in ${repo.name}`);
  return Buffer.from(await blob.arrayBuffer());
}

// Private storage used by the whole account (all private model, dataset and Space repos).
async function privateBytes() {
  let total = 0;
  for (const kind of ["models", "datasets", "spaces"]) {
    const r = await fetch(`https://huggingface.co/api/${kind}?author=${owner}&limit=1000&expand[]=usedStorage&expand[]=private`, { headers: { authorization: `Bearer ${credentials.accessToken}` } });
    if (!r.ok) throw new Error(`storage check ${kind}: ${r.status}`);
    for (const x of await r.json()) if (x.private) total += x.usedStorage || 0;
  }
  return total;
}

let uploading = Promise.resolve();
function upload(reason) {
  uploading = uploading.then(async () => {
    try {
      const model = JSON.parse(fs.readFileSync(LOCAL, "utf8"));
      const info = { model: which, steps: model.steps, validLoss: model.validLoss, trainedAt: new Date().toISOString(), reason };
      // The hosting laptop trains the code model too: never replace a copy that is further ahead.
      const current = await downloadFile({ repo, path: M.status, credentials });
      const cloudSteps = current ? JSON.parse(await current.text()).steps : 0;
      if (cloudSteps >= info.steps) return log(`Cloud copy is ahead (${cloudSteps} steps), not uploading ${info.steps}.`);
      const content = new Blob([fs.readFileSync(LOCAL)]);
      const files = [{ path: M.file, content }, { path: M.status, content: new Blob([JSON.stringify(info, null, 2)]) }];
      let kept = "";
      try {
        const used = await privateBytes();
        if (used + content.size < KEEP_UNTIL_BYTES) {
          files.push({ path: `${M.versions}/${which}-${String(info.steps).padStart(8, "0")}.json`, content });
          kept = `, version kept (${(used / 1e9).toFixed(1)} GB of private storage used)`;
        } else kept = `, storage at ${(used / 1e9).toFixed(1)} GB: not keeping more versions`;
      } catch (e) { kept = `, storage check failed (${e.message}): version not kept`; }
      await uploadFiles({ repo, credentials, commitTitle: `${which}: ${info.steps} steps (${reason})`, files });
      log(`Uploaded ${which} checkpoint (${info.steps} steps, ${reason})${kept}`);
    } catch (e) { log("Upload failed: " + e.message); }
  });
  return uploading;
}

async function main() {
  log(`Training the ${which} model for ${MINUTES} minutes (run ${process.env.GITHUB_RUN_NUMBER || "?"})`);
  fs.mkdirSync("/tmp/work", { recursive: true });
  fs.writeFileSync(LOCAL, await getFile(M.file));
  for (const p of M.data) {
    if (fs.existsSync(p)) continue;
    fs.mkdirSync(p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : ".", { recursive: true });
    fs.writeFileSync(p, await getFile(p));
    log(`Got ${p} (${(fs.statSync(p).size / 2 ** 20).toFixed(1)} MB)`);
  }
  let lastUpload = Date.now();
  const code = await new Promise((resolve) => {
    const child = spawn("node", ["train-tiny.js", "--resume", "--minutes", String(MINUTES), ...M.args, ...COMMON], {
      env: { ...process.env, AERO_MODEL_PATH: LOCAL, NODE_OPTIONS: "--max-old-space-size=10240" },
    });
    let buf = "";
    const onData = (d) => {
      buf += d;
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 1);
        if (!line) continue;
        log(line);
        if (line.includes("checkpoint saved") && Date.now() - lastUpload > UPLOAD_EVERY_MS) { lastUpload = Date.now(); upload("hourly"); }
      }
    };
    child.stdout.on("data", onData);
    child.stderr.on("data", onData);
    child.on("exit", resolve);
  });
  if (code !== 0) throw new Error(`Trainer exited with code ${code}`);
  await upload("end of run");
}

main().then(
  async () => { await uploading; process.exit(0); },
  async (e) => { log("Error: " + e.message); await uploading; process.exit(1); },
);
