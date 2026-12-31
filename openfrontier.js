// Loads aimar00/OpenFrontier-10K (MIT) from Hugging Face's free datasets-server JSON API,
// so no parquet library is needed. Each row gives a prompt, a short prose `reasoning` and a
// verified `solution`. They're cleaned the same way as Nemotron answers (code, LaTeX and tables
// dropped) because the word-level model only learns from plain prose.
// Extracted text is cached in data/openfrontier/default.txt, so it downloads only once.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { cleanAnswer } from "./nemotron.js";

const root = path.dirname(fileURLToPath(import.meta.url));
const API = "https://datasets-server.huggingface.co/rows?dataset=aimar00/OpenFrontier-10K&config=default&split=train";
const PAGE = 100;
export const OPENFRONTIER_CACHE = path.join(root, "data", "openfrontier", "default.txt");

async function fetchPage(offset) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(`${API}&offset=${offset}&length=${PAGE}`);
      if (res.status === 429 || res.status >= 500) {
        const wait = Number(res.headers.get("retry-after")) || 0;
        const e = new Error(`HTTP ${res.status}`);
        e.wait = wait * 1000;
        throw e;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 120)}`);
      return await res.json();
    } catch (error) {
      if (attempt >= 10) throw error;
      await new Promise((r) => setTimeout(r, Math.max(error.wait || 0, 5000 * attempt)));
    }
  }
}

function rowToDoc(row) {
  const parts = [];
  const prompt = cleanAnswer(row.prompt).split("\n")[0] || "";
  if (prompt && prompt.length < 300) parts.push(prompt);
  const reasoning = cleanAnswer(row.reasoning);
  if (reasoning) parts.push(reasoning);
  const solution = cleanAnswer(row.solution);
  if (solution) parts.push(solution);
  const doc = parts.join("\n");
  return doc.length >= 80 ? doc : "";
}

// Returns an array of text documents (one per usable row), up to `rows` dataset rows.
export async function loadOpenFrontier({ rows = 10051, log = console.log } = {}) {
  if (fs.existsSync(OPENFRONTIER_CACHE)) {
    const docs = fs.readFileSync(OPENFRONTIER_CACHE, "utf8").split("\n\n").filter(Boolean);
    log(`OpenFrontier-10K: ${docs.length.toLocaleString()} documents (cached)`);
    return docs;
  }
  fs.mkdirSync(path.dirname(OPENFRONTIER_CACHE), { recursive: true });
  const first = await fetchPage(0);
  const total = Math.min(rows, first.num_rows_total || rows);
  log(`OpenFrontier-10K: downloading ${total.toLocaleString()} rows...`);
  const pages = new Map([[0, first.rows]]);
  const offsets = [];
  for (let o = PAGE; o < total; o += PAGE) offsets.push(o);
  let done = 1;
  const worker = async () => {
    while (offsets.length) {
      const o = offsets.shift();
      pages.set(o, (await fetchPage(o)).rows);
      await new Promise((r) => setTimeout(r, 400)); // be gentle: the free API rate-limits bursts
      done += 1;
      if (done % 20 === 0) log(`  OpenFrontier: ${Math.min(done * PAGE, total).toLocaleString()}/${total.toLocaleString()} rows`);
    }
  };
  await Promise.all(Array.from({ length: 1 }, worker));
  const docs = [];
  for (const o of [...pages.keys()].sort((a, b) => a - b)) {
    for (const { row } of pages.get(o) || []) {
      const doc = rowToDoc(row).replace(/\n{2,}/g, "\n");
      if (doc) docs.push(doc);
    }
  }
  fs.writeFileSync(OPENFRONTIER_CACHE, docs.join("\n\n"));
  log(`OpenFrontier-10K: ${docs.length.toLocaleString()} documents, ${(docs.join("").length / 1e6).toFixed(1)} MB of text`);
  return docs;
}
