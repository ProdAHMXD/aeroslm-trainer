// Samples NVIDIA's Llama-Nemotron-Post-Training-Dataset (CC BY 4.0) straight from Hugging Face.
// The full dataset is ~130 GB, so instead of downloading it we read random byte ranges from each
// split's JSONL file and keep the complete lines inside them. Only final answers are kept:
// <think> reasoning, code blocks and LaTeX-heavy math are dropped because a word-level model
// can't learn anything useful from them. Extracted text is cached in data/nemotron/.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const BASE = "https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset/resolve/main/";
export const NEMOTRON_CACHE_DIR = path.join(root, "data", "nemotron");

export const SPLITS = {
  chat: "SFT/chat/chat.jsonl",
  safety: "SFT/safety/safety.jsonl",
  science: "SFT/science/science.jsonl",
  math: "SFT/math/math_v1.1.jsonl",
  code: "SFT/code/code_v1.1.jsonl",
  instruction: "RL/instruction_following/instruction_following.jsonl"
};

const CHUNK = 2 * 1024 * 1024;

async function fileSize(file) {
  const res = await fetch(BASE + file, { headers: { Range: "bytes=0-0" } });
  await res.arrayBuffer();
  const total = Number(res.headers.get("content-range")?.split("/")[1]);
  if (!Number.isFinite(total) || total <= 0) throw new Error(`Could not read the size of ${file} (HTTP ${res.status}).`);
  return total;
}

async function fetchRange(file, start, end) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(BASE + file, { headers: { Range: `bytes=${start}-${end}` } });
      if (res.status !== 206 && res.status !== 200) throw new Error(`HTTP ${res.status}`);
      return await res.text();
    } catch (error) {
      if (attempt >= 4) throw error;
      await new Promise((r) => setTimeout(r, 2000 * attempt));
    }
  }
}

// Turns one Nemotron answer into plain prose, or returns "" if there's nothing worth learning.
export function cleanAnswer(output) {
  let text = String(output || "");
  if (text.includes("<think>")) {
    const close = text.indexOf("</think>");
    if (close < 0) return "";
    text = text.slice(close + "</think>".length);
  }
  text = text
    .replace(/```[\s\S]*?```/g, "\n")          // code blocks
    .replace(/\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]/g, " ") // display math
    .replace(/\\\(|\\\)/g, "")                  // inline math delimiters
    .replace(/`([^`\n]*)`/g, "$1")
    .replace(/\[([^\]\n]+)\]\([^)\n]+\)/g, "$1") // markdown links -> link text
    .replace(/^\s{0,3}#{1,6}\s*/gm, "")         // headings
    .replace(/^\s*(?:[-*+•]|\d+[.)])\s+/gm, "")  // list markers
    .replace(/\*\*|__|\*/g, "")
    .replace(/^\s*\|.*\|\s*$/gm, "")            // tables
    .replace(/^\s*[-=_]{3,}\s*$/gm, "");
  const lines = text
    .split("\n")
    .map((line) => line.trim())
    // LaTeX / symbol soup lines teach nothing; keep lines that are mostly words.
    .filter((line) => line.length >= 20 && !/\\[a-z]+\{|\$/i.test(line) && (line.match(/[a-z]/gi) || []).length / line.length > 0.7);
  return lines.join("\n");
}

function linesFromChunk(body, fromStart) {
  const lines = body.split("\n");
  if (!fromStart) lines.shift(); // first line is partial
  lines.pop(); // last line is partial (or empty)
  const docs = [];
  for (const line of lines) {
    let row;
    try {
      row = JSON.parse(line);
    } catch {
      continue;
    }
    const answer = cleanAnswer(row.output);
    if (answer.length < 80) continue;
    const question = Array.isArray(row.input) ? row.input.filter((m) => m.role === "user").at(-1)?.content : "";
    const prompt = cleanAnswer(question).split("\n")[0] || "";
    docs.push(prompt && prompt.length < 300 ? `${prompt}\n${answer}` : answer);
  }
  return docs;
}

// Returns an array of text documents totalling roughly `mb` megabytes, spread over `splits`.
export async function loadNemotron({ mb = 40, splits = ["chat", "safety", "science"], log = console.log } = {}) {
  fs.mkdirSync(NEMOTRON_CACHE_DIR, { recursive: true });
  const perSplit = (mb * 1024 * 1024) / splits.length;
  const all = [];
  for (const split of splits) {
    const file = SPLITS[split];
    if (!file) throw new Error(`Unknown Nemotron split "${split}". Choose from: ${Object.keys(SPLITS).join(", ")}`);
    const cachePath = path.join(NEMOTRON_CACHE_DIR, `${split}.txt`);
    let cached = fs.existsSync(cachePath) ? fs.readFileSync(cachePath, "utf8") : "";
    const target = perSplit * 0.55; // cleaned text is roughly half the raw JSONL size
    if (cached.length < target) {
      const size = await fileSize(file);
      const chunks = Math.ceil((perSplit - cached.length / 0.55) / CHUNK);
      log(`Nemotron ${split}: fetching ${chunks} random 2 MB slices of a ${(size / 1e9).toFixed(2)} GB file...`);
      const docs = [];
      let done = 0;
      const offsets = Array.from({ length: chunks }, () => Math.floor(Math.random() * Math.max(1, size - CHUNK)));
      const worker = async () => {
        while (offsets.length) {
          const start = offsets.pop();
          const body = await fetchRange(file, start, Math.min(size - 1, start + CHUNK - 1));
          docs.push(...linesFromChunk(body, start === 0));
          done += 1;
          if (done % 5 === 0 || done === chunks) log(`  ${split}: ${done}/${chunks} slices`);
        }
      };
      await Promise.all(Array.from({ length: 4 }, worker));
      const added = [...new Set(docs)].join("\n\n");
      cached = cached ? `${cached}\n\n${added}` : added;
      fs.writeFileSync(cachePath, cached);
    }
    const docs = cached.split("\n\n").filter(Boolean);
    log(`Nemotron ${split}: ${docs.length.toLocaleString()} answers, ${(cached.length / 1e6).toFixed(1)} MB of text`);
    all.push(...docs);
  }
  return all;
}
