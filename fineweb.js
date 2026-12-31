// Samples HuggingFaceFW/fineweb (ODC-By) from the local parquet file data/fineweb/010_00000.parquet
// (~1M English web pages in 1,036 row groups of 1,000). Random row groups are read until roughly
// `mb` megabytes of text are collected, so each training run can see different pages.
// Light quality filter: confident English only, and pages that read like SEO spam are skipped.
// The sample is cached in data/fineweb/sample.txt; pass fresh=true for new pages.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";

const root = path.dirname(fileURLToPath(import.meta.url));
export const FINEWEB_FILE = path.join(root, "data", "fineweb", "010_00000.parquet");
export const FINEWEB_CACHE = path.join(root, "data", "fineweb", "sample.txt");

const SPAMMY = /\b(?:casino|viagra|cialis|porn|xxx|escort|payday loan|bitcoin generator|seo services?|buy followers|click here|free shipping|coupon code)\b/i;

function goodPage(row) {
  const text = String(row.text || "");
  if (row.language_score < 0.9 || text.length < 400) return "";
  if (SPAMMY.test(text)) return "";
  // Keep only proper paragraphs: drop menus, lists of links and other short fragments.
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l.length >= 60 && /[.!?]["')]?$/.test(l));
  const kept = lines.join("\n");
  return kept.length >= 300 ? kept : "";
}

export async function loadFineweb({ mb = 60, fresh = false, log = console.log } = {}) {
  const target = mb * 1e6;
  // The extracted text (sample.txt) is enough to train on; the big parquet is only needed for new pages.
  if (!fresh && fs.existsSync(FINEWEB_CACHE)) {
    const cacheSize = fs.statSync(FINEWEB_CACHE).size;
    if (cacheSize >= target * 0.95 || !fs.existsSync(FINEWEB_FILE)) {
      // Read only a random slice of the cache (it can be ~1 GB, too big for one string), so each
      // run sees different pages. The slice is trimmed to whole pages.
      const want = Math.min(cacheSize, Math.floor(target * 1.05));
      const start = cacheSize > want ? Math.floor(Math.random() * (cacheSize - want)) : 0;
      const buffer = Buffer.alloc(want);
      const fd = fs.openSync(FINEWEB_CACHE, "r");
      fs.readSync(fd, buffer, 0, want, start);
      fs.closeSync(fd);
      const docs = buffer.toString("utf8").split("\n\n").filter(Boolean);
      if (start > 0) docs.shift(); // starts mid-page
      if (start + want < cacheSize) docs.pop(); // ends mid-page
      log(`FineWeb: ${docs.length.toLocaleString()} pages, ${(want / 1e6).toFixed(0)} of ${(cacheSize / 1e6).toFixed(0)} MB (cached)`);
      return docs;
    }
  }
  if (!fs.existsSync(FINEWEB_FILE)) {
    log("FineWeb: data/fineweb/010_00000.parquet not found, skipping.");
    return [];
  }
  const file = await asyncBufferFromFile(FINEWEB_FILE);
  const metadata = await parquetMetadataAsync(file);
  const groups = metadata.row_groups.map((g, i) => i);
  for (let i = groups.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [groups[i], groups[j]] = [groups[j], groups[i]];
  }
  const starts = [];
  let rowStart = 0;
  for (const g of metadata.row_groups) {
    starts.push(rowStart);
    rowStart += Number(g.num_rows);
  }
  log(`FineWeb: sampling ~${mb} MB from ${Number(metadata.num_rows).toLocaleString()} web pages...`);
  const docs = [];
  let size = 0;
  let read = 0;
  for (const g of groups) {
    if (size >= target) break;
    const rows = await parquetReadObjects({
      file, metadata, compressors, columns: ["text", "language_score"],
      rowStart: starts[g], rowEnd: starts[g] + Number(metadata.row_groups[g].num_rows)
    });
    read += rows.length;
    for (const row of rows) {
      const page = goodPage(row);
      if (!page) continue;
      docs.push(page);
      size += page.length + 2;
    }
    if (read % 20000 === 0) log(`  FineWeb: ${read.toLocaleString()} pages read, ${(size / 1e6).toFixed(0)} MB kept`);
  }
  fs.writeFileSync(FINEWEB_CACHE, docs.join("\n\n"));
  log(`FineWeb: ${docs.length.toLocaleString()} good pages out of ${read.toLocaleString()} read, ${(size / 1e6).toFixed(0)} MB of text`);
  return docs;
}
