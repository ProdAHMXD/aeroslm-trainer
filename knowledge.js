// Local knowledge stores for Project Aero's own model:
//  - aero-knowledge.sqlite: pages collected by crawler.js (full-text searchable)
//  - remote Wiktionary dictionary queried over HTTP range requests (no download)

import path from "node:path";
import { fileURLToPath } from "node:url";
import Database from "better-sqlite3";
import { RemoteSqlite } from "./remote-sqlite.js";

const root = path.dirname(fileURLToPath(import.meta.url));
export const KNOWLEDGE_DB_PATH = process.env.AERO_KNOWLEDGE_DB || path.join(root, "aero-knowledge.sqlite");
export const DICTIONARY_URL =
  process.env.DICTIONARY_DB_URL ||
  "https://huggingface.co/datasets/wave101828228/Kaikki-Wiktionary-Ultimate-SQLite/resolve/main/kaikki_ultimate_raw.db";

export function openKnowledgeDb({ readonly = false } = {}) {
  const db = new Database(KNOWLEDGE_DB_PATH, { readonly, fileMustExist: readonly });
  if (!readonly) {
    db.pragma("journal_mode = WAL");
    db.exec(`
      CREATE TABLE IF NOT EXISTS pages (
        url TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        fetched_at INTEGER NOT NULL
      );
      CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(title, content, url UNINDEXED, tokenize = 'porter unicode61');
    `);
  }
  const upsert = readonly ? null : db.transaction(({ url, title, content }) => {
    db.prepare("DELETE FROM pages_fts WHERE url = ?").run(url);
    db.prepare(`
      INSERT INTO pages (url, title, content, fetched_at) VALUES (?, ?, ?, ?)
      ON CONFLICT(url) DO UPDATE SET title = excluded.title, content = excluded.content, fetched_at = excluded.fetched_at
    `).run(url, title, content, Date.now());
    db.prepare("INSERT INTO pages_fts (title, content, url) VALUES (?, ?, ?)").run(title, content, url);
  });
  return {
    savePage: (page) => upsert(page),
    search(query, limit = 3) {
      const terms = (query.toLowerCase().match(/[\p{L}\p{N}]{2,}/gu) || []).slice(0, 12);
      if (!terms.length) return [];
      const match = terms.map((t) => `"${t}"`).join(" OR ");
      return db.prepare(`
        SELECT title, url, snippet(pages_fts, 1, '**', '**', ' … ', 24) AS snippet
        FROM pages_fts WHERE pages_fts MATCH ? ORDER BY bm25(pages_fts) LIMIT ?
      `).all(match, limit);
    },
    allText(limitChars) {
      const out = [];
      let total = 0;
      for (const row of db.prepare("SELECT content FROM pages ORDER BY fetched_at DESC").iterate()) {
        out.push(row.content);
        total += row.content.length;
        if (total >= limitChars) break;
      }
      return out;
    },
    close: () => db.close()
  };
}

let dictionary = null;
let dictionaryTables = null;

export async function getDictionary() {
  if (!dictionary) dictionary = new RemoteSqlite(DICTIONARY_URL);
  try {
    await dictionary.open();
  } catch (error) {
    dictionary = null;
    throw error;
  }
  if (!dictionaryTables) {
    const table = dictionary.schema.find((s) => s.type === "table" && s.name === "dict");
    const index = dictionary.schema.find((s) => s.type === "index" && s.tableName === "dict" && /\(\s*word\s*\)/i.test(s.sql));
    if (!table || !index) throw new Error("Dictionary database does not have the expected dict table and word index.");
    dictionaryTables = { table: table.rootPage, wordIndex: index.rootPage };
  }
  return { db: dictionary, ...dictionaryTables };
}

function shorten(text, max) {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= max) return clean;
  const cut = clean.slice(0, max);
  const sentenceEnd = cut.lastIndexOf(". ");
  return sentenceEnd > max * 0.5 ? cut.slice(0, sentenceEnd + 1) : cut.slice(0, cut.lastIndexOf(" ")) + " …";
}

export function summarizeEntry(row) {
  const [word, lang, pos, json] = row;
  let data = {};
  try {
    data = JSON.parse(json);
  } catch {}
  const glosses = [];
  const examples = [];
  for (const sense of data.senses || []) {
    // Nested senses list parent headings first ("Terms relating to animals.", "A mammal of the
    // family Felidae."); the sense's own meaning is the last gloss.
    const list = sense.glosses || sense.raw_glosses || [];
    const gloss = list[list.length - 1];
    if (gloss && !/^terms relating to\b/i.test(gloss) && !glosses.includes(gloss) && glosses.length < 4) glosses.push(gloss);
    for (const example of sense.examples || []) {
      const text = typeof example?.text === "string" ? example.text.trim() : "";
      // Keep short single-line sentences; skip multi-line quotations (headlines, verse) and
      // quotations in other languages (they come with an English translation instead).
      if (
        text && !/\n| \/ /.test(text) && text.length >= 15 && text.length <= 220 &&
        !example.translation && !example.english && examples.length < 4
      ) examples.push(text);
    }
  }
  const ipa = (data.sounds || []).find((s) => s.ipa)?.ipa || "";
  return {
    word,
    lang,
    pos,
    glosses,
    examples,
    ipa,
    etymology: shorten(data.etymology_text || "", 320)
  };
}

// Looks up a word, trying the exact spelling then lower/capitalized forms. English entries are listed first.
export async function lookupWord(word, { limit = 6 } = {}) {
  const { db, table, wordIndex } = await getDictionary();
  const variants = [...new Set([word, word.toLowerCase(), word[0].toUpperCase() + word.slice(1).toLowerCase()])];
  for (const variant of variants) {
    const rowids = await db.findInIndex(wordIndex, variant, 40);
    if (!rowids.length) continue;
    // Peek at word/lang/pos only (one page per row), then fetch full JSON for the entries we show.
    const peeks = await Promise.all(rowids.map(async (id) => ({ id, row: await db.getRow(table, id, { localOnly: true }).catch(() => null) })));
    const chosen = peeks
      .filter((p) => p.row)
      .sort((a, b) => (b.row[1] === "English") - (a.row[1] === "English"))
      .slice(0, limit + 2);
    const rows = (await Promise.all(chosen.map((p) => db.getRow(table, p.id)))).filter(Boolean);
    const entries = rows.map(summarizeEntry).filter((e) => e.glosses.length);
    entries.sort((a, b) => (b.lang === "English") - (a.lang === "English"));
    return entries.slice(0, limit);
  }
  return [];
}
