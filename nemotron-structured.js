// Loads nvidia/Nemotron-RL-Instruction-Following-Structured-Outputs-v2 (CC BY 4.0), downloaded in
// full to data/nemotron-structured/ (direct_generation, diversified_tasks, tool_calling_extraction).
// It is an RL dataset: each row is a prompt only (a JSON/YAML/XML/TOML/CSV schema plus a prose
// "document" to extract from), with no model answers. The word-level model can only learn from
// prose, so we keep the documents' paragraphs and drop schemas, code, regexes and markup.
// Identical paragraphs (the same document reused with different schemas) are kept once.
// Extracted text is cached in data/nemotron-structured/documents.txt.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";
import { cleanAnswer } from "./nemotron.js";

const root = path.dirname(fileURLToPath(import.meta.url));
export const STRUCTURED_DIR = path.join(root, "data", "nemotron-structured");
export const STRUCTURED_CACHE = path.join(STRUCTURED_DIR, "documents.txt");
// Every 33rd document (~3%) is never trained on, so models can be compared on text they haven't seen.
export const STRUCTURED_HOLDOUT = path.join(STRUCTURED_DIR, "holdout.txt");
const isHoldout = (i) => i % 33 === 32;
export const STRUCTURED_SPLITS = ["direct_generation", "diversified_tasks", "tool_calling_extraction"];

// Lines that are schema, markup or data rather than sentences.
const NOT_PROSE = /^[\s"'<{[\]}>,]|":|[{}<>]|\b(?:additionalProperties|maxLength|minLength|minimum|maximum|enum|pattern|required|properties|type)\b\s*[:=]|^[\w.-]+\s*[:=]\s*\S*$|,\S+,/;
// Instruction boilerplate repeated in every row teaches the model to parrot it.
const BOILERPLATE = /\b(?:schema|response format|output format|strictly adhere|adheres? to|conform(?:s|ing)? to|regular expression|json|yaml|xml|toml|csv|field|fields|character limit|data type|string|boolean|integer)\b/i;

function textOf(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) return content.map((c) => (typeof c === "string" ? c : c?.text || "")).join("\n");
  return "";
}

export function rowParagraphs(row) {
  const messages = row?.responses_create_params?.input || [];
  const out = [];
  for (const message of messages) {
    if (message?.role === "system") continue;
    const text = textOf(message?.content);
    // Messages that are mostly schema have few letters.
    if (!text || (text.match(/[a-z]/gi) || []).length / text.length < 0.55) continue;
    const lines = cleanAnswer(text.replace(/\r/g, "")).split("\n");
    for (const raw of lines) {
      const line = raw.replace(/\[(?:\d+|citation needed|note \d+)\]/gi, "").replace(/\s{2,}/g, " ").trim();
      if (NOT_PROSE.test(line) || BOILERPLATE.test(line)) continue;
      if (line.length < 60 || !/[.!?]["')]?$/.test(line)) continue;
      out.push(line);
    }
  }
  return out;
}

export async function loadNemotronStructured({ log = console.log, fresh = false } = {}) {
  if (!fresh && fs.existsSync(STRUCTURED_CACHE)) {
    const all = fs.readFileSync(STRUCTURED_CACHE, "utf8").split("\n\n").filter(Boolean);
    if (!fs.existsSync(STRUCTURED_HOLDOUT)) fs.writeFileSync(STRUCTURED_HOLDOUT, all.filter((d, i) => isHoldout(i)).join("\n\n"));
    const docs = all.filter((d, i) => !isHoldout(i));
    log(`Nemotron structured-outputs: ${docs.length.toLocaleString()} documents (cached, ${(all.length - docs.length).toLocaleString()} held out for testing)`);
    return docs;
  }
  const seen = new Set();
  const docs = [];
  let rows = 0;
  let size = 0;
  for (const split of STRUCTURED_SPLITS) {
    const fileName = path.join(STRUCTURED_DIR, `${split}.parquet`);
    if (!fs.existsSync(fileName)) {
      log(`Nemotron structured-outputs: ${split}.parquet missing, skipping.`);
      continue;
    }
    const file = await asyncBufferFromFile(fileName);
    const metadata = await parquetMetadataAsync(file);
    let start = 0;
    for (const group of metadata.row_groups) {
      const end = start + Number(group.num_rows);
      const batch = await parquetReadObjects({ file, metadata, compressors, columns: ["responses_create_params"], rowStart: start, rowEnd: end });
      start = end;
      for (const row of batch) {
        rows += 1;
        const kept = [];
        for (const paragraph of rowParagraphs(row)) {
          const key = crypto.createHash("sha1").update(paragraph.toLowerCase()).digest("base64");
          if (seen.has(key)) continue;
          seen.add(key);
          kept.push(paragraph);
        }
        const doc = kept.join("\n");
        if (doc.length >= 200) {
          docs.push(doc);
          size += doc.length + 2;
        }
      }
    }
    log(`  ${split}: ${rows.toLocaleString()} rows read so far, ${docs.length.toLocaleString()} documents, ${(size / 1e6).toFixed(1)} MB of prose`);
  }
  if (docs.length) {
    fs.writeFileSync(STRUCTURED_CACHE, docs.join("\n\n"));
    fs.writeFileSync(STRUCTURED_HOLDOUT, docs.filter((d, i) => isHoldout(i)).join("\n\n"));
  }
  log(`Nemotron structured-outputs: ${docs.length.toLocaleString()} documents from ${rows.toLocaleString()} rows, ${(size / 1e6).toFixed(1)} MB`);
  return docs.filter((d, i) => !isHoldout(i));
}

// `node nemotron-structured.js` extracts once and prints a sample.
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const docs = await loadNemotronStructured({ fresh: true });
  for (const d of docs.slice(0, 3)) console.log("\n---\n" + d.slice(0, 700));
}
