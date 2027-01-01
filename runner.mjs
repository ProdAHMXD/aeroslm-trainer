// Runs inside the private AeroSLM trainer Space: keeps training the AeroSLM code model in rounds,
// uploads checkpoints to a private model repo, and shows progress on port 7860.
import http from "node:http";
import fs from "node:fs";
import { spawn } from "node:child_process";
import { downloadFile, uploadFiles } from "@huggingface/hub";

const credentials = { accessToken: process.env.HF_TOKEN };
const repo = { type: "model", name: process.env.CHECKPOINT_REPO || "AeroSLM/aeroslm-checkpoints" };
const FILE = "aero-slm-code.json";
const MODEL = "/tmp/work/" + FILE;
const ROUNDS = Number(process.env.ROUNDS || 6);
const MINUTES = Number(process.env.ROUND_MINUTES || 240);
const UPLOAD_EVERY_MS = Number(process.env.UPLOAD_MINUTES || 60) * 60_000;
const ARGS = (process.env.TRAIN_ARGS || "--code-mb 80 --crawled 0 --nemotron-mb 0 --openfrontier-rows 0 --structured 0 --fineweb-mb 0 --dict-chunks 0 --batch 128 --workers 2").split(/\s+/);

const state = { status: "starting", round: 0, rounds: ROUNDS, lastUpload: null, lastStep: "", started: new Date().toISOString() };
const lines = [];
const log = (line) => { lines.push(`[${new Date().toISOString().slice(11, 19)}] ${line}`); if (lines.length > 300) lines.shift(); console.log(line); };

const ACTIONS = !!process.env.GITHUB_ACTIONS;
if (!ACTIONS) http.createServer((req, res) => {
  if (req.url === "/status.json") { res.writeHead(200, { "content-type": "application/json" }); return res.end(JSON.stringify({ ...state, log: lines.slice(-40) })); }
  const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
  res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
  res.end(`<!DOCTYPE html><meta http-equiv="refresh" content="30"><title>AeroSLM Trainer</title>
<body style="font-family:Segoe UI,sans-serif;background:linear-gradient(#0b6fd0,#bfe9ff);min-height:100vh;margin:0;padding:24px">
<div style="max-width:960px;margin:auto;background:rgba(255,255,255,.85);border-radius:18px;padding:20px">
<h2 style="margin-top:0;color:#063d7a">AeroSLM code model: training in the cloud</h2>
<p><b>Status:</b> ${esc(state.status)} · <b>Round</b> ${state.round}/${ROUNDS} (${MINUTES} min each) · <b>Last upload:</b> ${state.lastUpload || "none yet"}</p>
<p><b>Latest:</b> ${esc(state.lastStep)}</p>
<pre style="background:#062a55;color:#bfe9ff;padding:12px;border-radius:10px;overflow:auto;max-height:60vh">${esc(lines.slice(-80).join("\n"))}</pre></div>`);
}).listen(7860, () => log("Status page on port 7860"));

let uploading = Promise.resolve();
function upload(reason) {
  uploading = uploading.then(async () => {
    try {
      const model = JSON.parse(fs.readFileSync(MODEL, "utf8"));
      const info = { steps: model.steps, validLoss: model.meta?.validLoss ?? model.validLoss, trainedAt: new Date().toISOString(), reason };
      // The hosting laptop trains too (train-forever.mjs): never replace a copy that is further ahead.
      const current = await downloadFile({ repo, path: "status.json", credentials });
      const cloudSteps = current ? JSON.parse(await current.text()).steps : 0;
      if (cloudSteps >= info.steps) { log(`Cloud copy is ahead (${cloudSteps} steps), not uploading ${info.steps}.`); return; }
      await uploadFiles({
        repo, credentials, commitTitle: `Checkpoint: ${info.steps} steps (${reason})`,
        files: [
          { path: FILE, content: new Blob([fs.readFileSync(MODEL)]) },
          { path: "status.json", content: new Blob([JSON.stringify(info, null, 2)]) },
        ],
      });
      state.lastUpload = `${info.trainedAt.slice(0, 16).replace("T", " ")} UTC, ${info.steps} steps`;
      log(`Uploaded checkpoint (${info.steps} steps, ${reason})`);
    } catch (e) { log("Upload failed: " + e.message); }
  });
  return uploading;
}

async function main() {
  fs.mkdirSync("/tmp/work", { recursive: true });
  state.status = "downloading the latest checkpoint";
  const blob = await downloadFile({ repo, path: FILE, credentials });
  if (!blob) throw new Error(`No ${FILE} in ${repo.name}: run deploy/cloud-train/launch.mjs on the PC first.`);
  fs.writeFileSync(MODEL, Buffer.from(await blob.arrayBuffer()));
  log(`Got ${FILE} (${(blob.size / 2 ** 20).toFixed(1)} MB)`);
  // Training data lives in the private checkpoint repo, not in the public trainer code.
  for (const f of ["sample.txt", "rust-apps.txt"]) {
    const target = `data/code/${f}`;
    if (fs.existsSync(target)) continue;
    const data = await downloadFile({ repo, path: target, credentials });
    if (!data) throw new Error(`Missing ${target} in ${repo.name}`);
    fs.mkdirSync("data/code", { recursive: true });
    fs.writeFileSync(target, Buffer.from(await data.arrayBuffer()));
    log(`Got ${target} (${(data.size / 2 ** 20).toFixed(1)} MB)`);
  }

  for (let round = 1; round <= ROUNDS; round++) {
    state.round = round;
    state.status = "training";
    log(`Round ${round}/${ROUNDS}: training for ${MINUTES} minutes`);
    let lastUpload = Date.now();
    const code = await new Promise((resolve) => {
      const child = spawn("node", ["train-tiny.js", "--resume", "--minutes", String(MINUTES), ...ARGS], {
        env: { ...process.env, AERO_MODEL_PATH: MODEL, NODE_OPTIONS: "--max-old-space-size=8192" },
      });
      let buf = "";
      const onData = (d) => {
        buf += d;
        let i;
        while ((i = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, i).trim();
          buf = buf.slice(i + 1);
          if (!line) continue;
          if (line.startsWith("step ")) state.lastStep = line;
          log(line);
          if (line.includes("checkpoint saved") && Date.now() - lastUpload > UPLOAD_EVERY_MS) { lastUpload = Date.now(); upload("hourly"); }
        }
      };
      child.stdout.on("data", onData);
      child.stderr.on("data", onData);
      child.on("exit", resolve);
    });
    if (code !== 0 && ACTIONS) throw new Error(`Trainer exited with code ${code}`);
    if (code !== 0) { log(`Trainer exited with code ${code}`); state.status = "trainer error, retrying in 5 minutes"; await new Promise((r) => setTimeout(r, 300_000)); continue; }
    await upload(`end of round ${round}`);
  }
  state.status = "finished all rounds (restart the Space to train more)";
  log(state.status);
}

main().then(
  async () => { if (ACTIONS) { await uploading; process.exit(0); } },
  async (e) => { state.status = "error: " + e.message; log(state.status); if (ACTIONS) { await uploading; process.exit(1); } },
);
