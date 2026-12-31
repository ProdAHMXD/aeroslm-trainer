// C, C#, C++ and Rust code for the AeroSLM code model:
//   data/code/sample.txt     C, C#, C++, Rust from GitHub + Rosetta Code (fetch-code.mjs)
//   data/code/rust-apps.txt  Rust that builds apps: GUIs, terminal apps, CLIs, servers, games (fetch-rust-apps.mjs)
// Each program starts with a "// language: <lang> | <name or kind>" line and ends with a blank line.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
export const CODE_FILES = [path.join(root, "data", "code", "sample.txt"), path.join(root, "data", "code", "rust-apps.txt")];

// `mb` caps each file, so the Rust app code is never crowded out.
export async function loadCode({ mb = 80, log = console.log } = {}) {
  const programs = [];
  for (const file of CODE_FILES) {
    if (!fs.existsSync(file)) {
      log(`Code: ${path.basename(file)} missing (run node ${file.includes("rust-apps") ? "fetch-rust-apps.mjs" : "fetch-code.mjs"})`);
      continue;
    }
    const text = fs.readFileSync(file, "utf8").slice(0, mb * 1e6);
    programs.push(...text.split(/\n\n(?=\/\/ language: )/).filter((p) => p.length > 80));
  }
  const counts = {};
  for (const p of programs) {
    const lang = p.match(/^\/\/ language: (\w+)/)?.[1] || "?";
    counts[lang] = (counts[lang] || 0) + 1;
  }
  log(`Code programs: ${Object.entries(counts).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(", ")}`);
  return programs;
}
