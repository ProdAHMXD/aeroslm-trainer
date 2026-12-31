// Trains AeroSLM from scratch on NVIDIA's Llama-Nemotron post-training answers, your crawled pages
// and samples of the remote Wiktionary database.
// Usage: node train-tiny.js [--mode word|char] [--steps 6000] [--minutes 0] [--batch 32] [--workers 4]
//                           [--nemotron-mb 40] [--nemotron-splits chat,safety,science] [--dict-chunks 2500]
//                           [--openfrontier-rows 10051] [--fineweb-mb 60] [--code-mb 0] [--crawled 1] [--structured 1] [--vocab 6000] [--hidden 256] [--context 8] [--embed 64] [--lr 0.002] [--resume]
// --code-mb N adds N MB of C/C#/C++/Rust code (data/code, from fetch-code.mjs). --crawled 0 leaves out crawled pages.
// --minutes N trains for N minutes instead of a fixed step count. --resume keeps training the saved model.
// Ctrl+C stops early and still saves. A checkpoint is written every 10 minutes.
// Word mode (default) learns a vocabulary of real words, so everything it writes is a real word.
// Saves the trained weights to aero-tiny-model.json, which the server loads automatically.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";
import { KNOWLEDGE_DB_PATH, getDictionary, openKnowledgeDb, summarizeEntry } from "./knowledge.js";
import { loadNemotron } from "./nemotron.js";
import { loadOpenFrontier } from "./openfrontier.js";
import { loadFineweb } from "./fineweb.js";
import { loadNemotronStructured } from "./nemotron-structured.js";
import { loadCode } from "./code.js";
import { TinyCharModel, buildVocab, cleanText, tokenizeWords } from "./tiny-model.js";
import { createMemory, kernelAvailable, planLayout, viewsFor } from "./tiny-kernel.js";

const root = path.dirname(fileURLToPath(import.meta.url));
export const MODEL_PATH = process.env.AERO_MODEL_PATH || path.join(root, "aero-tiny-model.json");

const FORM_OF = /^(?:(?:obsolete|archaic|dated|rare|nonstandard|alternative|eye[- ]dialect|informal|misspelling|plural|singular|simple past|past|present|third[- ]person|first[- ]person|second[- ]person|comparative|superlative|abbreviation|initialism|acronym|clipping|contraction|romanization|synonym)\b[^.]*\bof\b)/i;

const SHARED = { minutes: 0, workers: Math.min(4, os.availableParallelism?.() || os.cpus().length), nemotronMb: 40, nemotronSplits: "chat,safety,science", openfrontierRows: 10051, finewebMb: 60, codeMb: 0, crawled: 1, structured: 1, resume: false };
const DEFAULTS = {
  word: { ...SHARED, steps: 6000, batch: 32, dictChunks: 2500, vocab: 6000, hidden: 256, context: 8, embed: 64, lr: 0.002 },
  char: { ...SHARED, steps: 6000, batch: 32, dictChunks: 400, vocab: 72, hidden: 256, context: 12, embed: 24, lr: 0.003 }
};
const CHECKPOINT_MS = 10 * 60 * 1000;

function parseArgs(argv) {
  const modeIndex = argv.indexOf("--mode");
  const mode = modeIndex >= 0 ? argv[modeIndex + 1] : "word";
  if (!DEFAULTS[mode]) throw new Error("--mode must be 'word' or 'char'.");
  const options = { mode, ...DEFAULTS[mode] };
  const names = {
    "--steps": "steps", "--minutes": "minutes", "--batch": "batch", "--workers": "workers", "--dict-chunks": "dictChunks",
    "--nemotron-mb": "nemotronMb", "--openfrontier-rows": "openfrontierRows", "--fineweb-mb": "finewebMb", "--code-mb": "codeMb", "--crawled": "crawled", "--structured": "structured", "--vocab": "vocab", "--hidden": "hidden", "--context": "context", "--embed": "embed", "--lr": "lr"
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--mode") {
      i++;
      continue;
    }
    if (argv[i] === "--resume") {
      options.resume = true;
      continue;
    }
    if (argv[i] === "--nemotron-splits") {
      options.nemotronSplits = argv[++i] || "";
      continue;
    }
    const key = names[argv[i]];
    if (!key) throw new Error(`Unknown option ${argv[i]}`);
    const value = Number(argv[++i]);
    if (!Number.isFinite(value) || value < 0) throw new Error(`${argv[i - 1]} needs a non-negative number.`);
    options[key] = value;
  }
  if (options.vocab > 65000) throw new Error("--vocab must be at most 65000.");
  options.workers = Math.max(1, Math.floor(options.workers));
  return options;
}

async function collectCorpus({ dictChunks, mode, nemotronMb, nemotronSplits, openfrontierRows, finewebMb, codeMb, crawled, structured }) {
  const docs = [];
  if (codeMb > 0) docs.push(...(await loadCode({ mb: codeMb })));
  if (!crawled) {
    console.log("Crawled pages: left out (--crawled 0)");
  } else if (fs.existsSync(KNOWLEDGE_DB_PATH)) {
    const kb = openKnowledgeDb({ readonly: true });
    const pages = kb.allText(3_000_000);
    kb.close();
    docs.push(...pages);
    console.log(`Crawled pages: ${pages.length}`);
  } else {
    console.log("Crawled pages: 0 (run crawler.js first to add your own sites)");
  }

  const splits = nemotronSplits.split(",").map((s) => s.trim()).filter(Boolean);
  if (nemotronMb > 0 && splits.length) {
    const answers = await loadNemotron({ mb: nemotronMb, splits });
    docs.push(...answers);
    console.log(`Nemotron answers used: ${answers.length.toLocaleString()}`);
  }

  if (openfrontierRows > 0) {
    const frontier = await loadOpenFrontier({ rows: openfrontierRows });
    docs.push(...frontier);
    console.log(`OpenFrontier-10K documents used: ${frontier.length.toLocaleString()}`);
  }

  if (structured > 0) {
    const documents = await loadNemotronStructured();
    docs.push(...documents);
    console.log(`Nemotron structured-outputs documents used: ${documents.length.toLocaleString()}`);
  }

  if (finewebMb > 0) {
    const pages = await loadFineweb({ mb: finewebMb });
    docs.push(...pages);
    console.log(`FineWeb pages used: ${pages.length.toLocaleString()}`);
  }

  if (dictChunks > 0) {
    console.log(`Sampling the remote Wiktionary database (${dictChunks} random chunks of 64 KB)...`);
    const { db, table } = await getDictionary();
    let english = 0;
    let examples = 0;
    const rows = await db.sampleRows(table, {
      chunks: dictChunks,
      onRow(values) {
        if (values.length < 4 || values[1] !== "English") return;
        const entry = summarizeEntry(values);
        if (!entry.glosses.length || entry.glosses.every((g) => FORM_OF.test(g))) return;
        english += 1;
        // Each definition becomes a sentence: "serendipity is a noun meaning ...".
        // Grammatical cross-references ("plural of cat") teach nothing, so they're skipped.
        for (const gloss of entry.glosses) {
          if (FORM_OF.test(gloss)) continue;
          const sentence = gloss.replace(/\s+/g, " ").trim().replace(/[^.!?]$/, "$&.");
          docs.push(mode === "word" ? `${entry.word} is a ${entry.pos} meaning ${sentence}` : `${entry.word} (${entry.pos}): ${sentence}`);
        }
        // Real example sentences teach proper English word order.
        for (const example of entry.examples) {
          docs.push(example);
          examples += 1;
        }
        if (mode === "char" && entry.etymology) docs.push(entry.etymology);
      }
    });
    console.log(`Dictionary rows read: ${rows}, English entries used: ${english}, example sentences: ${examples}`);
  }
  // Shuffle so the validation split (the last 5%) is a fair mix of every source.
  for (let i = docs.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [docs[i], docs[j]] = [docs[j], docs[i]];
  }
  return cleanText(docs.join("\n"));
}

function shared(source, ArrayType = Float32Array) {
  const view = new ArrayType(new SharedArrayBuffer(source.byteLength));
  view.set(source);
  return view;
}

// Runs minibatches across worker threads that write gradients into shared memory; Adam runs here.
// With the SIMD kernel (tiny-kernel.wasm), params, gradients and scratch live in one shared
// WebAssembly memory; otherwise each array gets its own SharedArrayBuffer (plain JS math).
function startWorkers(model, trainIds, count) {
  const ids = shared(trainIds, Uint16Array);
  const useKernel = kernelAvailable() && model.V % 4 === 0;
  let layout = null;
  let memory = null;
  if (useKernel) {
    layout = planLayout(model, count);
    memory = createMemory(layout);
    const views = viewsFor(memory, layout.params, layout.lengths);
    for (const key of Object.keys(model.params)) {
      views[key].set(model.params[key]);
      model.params[key] = views[key];
    }
  } else {
    for (const key of Object.keys(model.params)) model.params[key] = shared(model.params[key]);
  }
  console.log(`Math: ${useKernel ? "WebAssembly SIMD kernel" : "plain JavaScript (tiny-kernel.wasm missing; run node build-kernel.js)"}`);
  const workers = Array.from({ length: count }, (_, index) => {
    const grads = useKernel
      ? viewsFor(memory, layout.perWorker[index].grads, layout.lengths)
      : Object.fromEntries(Object.entries(model.params).map(([k, v]) => [k, new Float32Array(new SharedArrayBuffer(v.byteLength))]));
    const base = {
      vocab: model.vocab,
      config: { context: model.C, embed: model.D, hidden: model.H, mode: model.mode },
      ids: ids.buffer
    };
    const worker = new Worker(new URL("./train-worker.js", import.meta.url), {
      workerData: useKernel
        ? { ...base, memory, layout, index }
        : {
            ...base,
            params: Object.fromEntries(Object.entries(model.params).map(([k, v]) => [k, v.buffer])),
            grads: Object.fromEntries(Object.entries(grads).map(([k, v]) => [k, v.buffer]))
          }
    });
    return { worker, grads };
  });
  const run = (w, n, scale) => new Promise((resolve, reject) => {
    w.worker.once("message", resolve);
    w.worker.once("error", reject);
    w.worker.postMessage({ count: n, scale });
  });
  return {
    async step(batch, lr) {
      const share = Math.ceil(batch / workers.length);
      const losses = await Promise.all(workers.map((w, i) => run(w, Math.max(0, Math.min(share, batch - i * share)), 1 / batch)));
      for (const key of Object.keys(model.params)) {
        const total = model.grads[key];
        total.set(workers[0].grads[key]);
        for (let w = 1; w < workers.length; w++) {
          const g = workers[w].grads[key];
          for (let i = 0; i < total.length; i++) total[i] += g[i];
        }
      }
      for (const w of workers) w.worker.removeAllListeners("error");
      model.adamStep(lr);
      return losses.reduce((a, b) => a + b, 0) / batch;
    },
    stop: () => Promise.all(workers.map((w) => w.worker.terminate()))
  };
}

function save(model, extra) {
  const tmp = MODEL_PATH + ".tmp";
  fs.writeFileSync(tmp, JSON.stringify(model.toJSON({ trainedAt: Date.now(), ...extra })));
  fs.renameSync(tmp, MODEL_PATH);
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  let resumed = null;
  if (options.resume) {
    if (!fs.existsSync(MODEL_PATH)) throw new Error(`--resume needs an existing ${path.basename(MODEL_PATH)}.`);
    resumed = TinyCharModel.fromJSON(JSON.parse(fs.readFileSync(MODEL_PATH, "utf8")));
    options.mode = resumed.mode;
    console.log(`Resuming the saved model (${resumed.steps.toLocaleString()} steps so far).`);
  }
  console.log(`Mode: ${options.mode}-level`);
  const corpus = await collectCorpus(options);
  if (corpus.length < 5000) {
    throw new Error(`Only ${corpus.length} characters of training text. Crawl some sites or raise --dict-chunks / --nemotron-mb.`);
  }
  // Split at a line break so the validation text starts with a whole document.
  const split = corpus.indexOf("\n", Math.floor(corpus.length * 0.95)) + 1 || Math.floor(corpus.length * 0.95);
  const model = resumed || new TinyCharModel({
    vocab: buildVocab(corpus, options.vocab, options.mode),
    mode: options.mode,
    context: options.context,
    embed: options.embed,
    hidden: options.hidden
  });
  const trainIds = model.encode(corpus.slice(0, split));
  const validIds = model.encode(corpus.slice(split));
  const unknownShare = trainIds.reduce((n, id) => n + (id === 1), 0) / trainIds.length;
  const paramCount = Object.values(model.params).reduce((n, p) => n + p.length, 0);
  const corpusWords = tokenizeWords(corpus).length;
  console.log(
    `Corpus: ${corpus.length.toLocaleString()} chars, ${corpusWords.toLocaleString()} words | vocab ${model.V} ` +
    `(${(100 * (1 - unknownShare)).toFixed(1)}% of text covered) | ${paramCount.toLocaleString()} parameters`
  );
  const budgetMs = options.minutes * 60 * 1000;
  console.log(
    `Training ${budgetMs ? `for ${options.minutes} minutes` : `${options.steps} steps`} x batch ${options.batch} on ${options.workers} threads ` +
    `(random-guess loss = ln(${model.V}) = ${Math.log(model.V).toFixed(2)})`
  );

  const backupPath = MODEL_PATH.replace(/\.json$/, ".previous.json");
  const hadPrevious = fs.existsSync(MODEL_PATH);
  if (hadPrevious) fs.copyFileSync(MODEL_PATH, backupPath);

  model.initTraining();
  const pool = startWorkers(model, trainIds, options.workers);
  let stopRequested = false;
  process.once("SIGINT", () => {
    stopRequested = true;
    console.log("\nStopping after this step and saving...");
  });
  const meta = { corpusChars: corpus.length, corpusWords, sources: `nemotron(${options.nemotronSplits})${options.openfrontierRows ? " + openfrontier-10k" : ""}${options.structured ? " + nemotron-structured-outputs-v2" : ""}${options.finewebMb ? " + fineweb" : ""}${options.codeMb ? " + code(c,cpp,cs,rust)" : ""}${options.dictChunks ? " + wiktionary" : ""}${options.crawled ? " + crawled pages" : ""}` };
  const started = Date.now();
  let lastCheckpoint = started;
  let lastLog = started;
  let running = null;
  for (let step = 1; ; step++) {
    const elapsed = Date.now() - started;
    const progress = budgetMs ? elapsed / budgetMs : (step - 1) / options.steps;
    if (progress >= 1 || stopRequested) break;
    // Short warmup, then cosine decay to 10% of the base learning rate.
    // Resumed runs restart Adam with empty moment estimates, so they also need a (longer) warmup.
    const warm = Math.min(1, step / (resumed ? 500 : 200));
    const lr = options.lr * warm * (0.1 + 0.45 * (1 + Math.cos(Math.PI * progress)));
    const loss = await pool.step(options.batch, lr);
    running = running === null ? loss : running * 0.98 + loss * 0.02;
    const now = Date.now();
    if (now - lastLog > 30_000 || step % 500 === 0) {
      lastLog = now;
      const left = budgetMs ? budgetMs - (now - started) : ((now - started) / step) * (options.steps - step);
      const rate = (step * options.batch) / ((now - started) / 1000);
      console.log(`step ${step}  train loss ${running.toFixed(3)}  lr ${lr.toExponential(1)}  ${rate.toFixed(0)} samples/s  ${((now - started) / 60000).toFixed(1)} min elapsed, ~${(left / 60000).toFixed(0)} min left`);
    }
    if (now - lastCheckpoint > CHECKPOINT_MS) {
      lastCheckpoint = now;
      save(model, { ...meta, validLoss: model.evaluate(validIds, 500) });
      console.log(`  checkpoint saved (${model.steps.toLocaleString()} total steps)`);
    }
  }
  await pool.stop();
  const validLoss = model.evaluate(validIds);
  console.log(`Validation loss: ${validLoss.toFixed(3)} (perplexity ${Math.exp(validLoss).toFixed(1)})`);
  for (const seed of options.codeMb ? ["#include <stdio.h>\nint main", "fn main() {", "public static void", "std::vector<int>"] : ["a cat is a", "the best way to", "water", "how do i"]) {
    console.log(`Sample "${seed}": ${model.generate(seed, { maxChars: 160, maxTokens: 30, temperature: 0.7, topK: 20 })}`);
  }
  save(model, { ...meta, validLoss });
  console.log(`Saved ${MODEL_PATH}${hadPrevious ? ` (previous model kept as ${path.basename(backupPath)})` : ""}`);
  process.exit(0);
}

main().catch((error) => {
  console.error(`Training failed: ${error.message}`);
  process.exit(1);
});
