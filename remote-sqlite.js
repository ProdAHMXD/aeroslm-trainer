// Read-only SQLite reader that works over HTTP range requests.
// Lets Project Aero query a huge remote .db file (e.g. on Hugging Face) without downloading it.

const USER_AGENT = "ProjectAero/1.0";

function readVarint(buf, pos) {
  let value = 0;
  for (let i = 0; i < 8; i++) {
    const byte = buf[pos + i];
    value = value * 128 + (byte & 0x7f);
    if (!(byte & 0x80)) return [value, i + 1];
  }
  return [value * 256 + buf[pos + 8], 9];
}

function readSignedInt(buf, pos, size) {
  switch (size) {
    case 1: return buf.readInt8(pos);
    case 2: return buf.readInt16BE(pos);
    case 3: return buf.readIntBE(pos, 3);
    case 4: return buf.readInt32BE(pos);
    case 6: return buf.readIntBE(pos, 6);
    default: return Number(buf.readBigInt64BE(pos));
  }
}

export function decodeRecord(buf) {
  const [headerSize, first] = readVarint(buf, 0);
  const types = [];
  let p = first;
  while (p < headerSize) {
    const [type, len] = readVarint(buf, p);
    types.push(type);
    p += len;
  }
  const values = [];
  let offset = headerSize;
  for (const type of types) {
    if (type === 0) values.push(null);
    else if (type >= 1 && type <= 6) {
      const size = [0, 1, 2, 3, 4, 6, 8][type];
      values.push(readSignedInt(buf, offset, size));
      offset += size;
    } else if (type === 7) {
      values.push(buf.readDoubleBE(offset));
      offset += 8;
    } else if (type === 8) values.push(0);
    else if (type === 9) values.push(1);
    else if (type >= 12) {
      const size = type % 2 === 0 ? (type - 12) / 2 : (type - 13) / 2;
      const slice = buf.subarray(offset, offset + size);
      values.push(type % 2 === 0 ? Buffer.from(slice) : slice.toString("utf8"));
      offset += size;
    } else {
      values.push(null);
    }
  }
  return values;
}

class Semaphore {
  constructor(limit) {
    this.limit = limit;
    this.active = 0;
    this.waiting = [];
  }
  async run(task) {
    if (this.active >= this.limit) await new Promise((resolve) => this.waiting.push(resolve));
    this.active += 1;
    try {
      return await task();
    } finally {
      this.active -= 1;
      this.waiting.shift()?.();
    }
  }
}

export class RemoteSqlite {
  constructor(url, { maxCachedPages = 8192, concurrency = 6, timeoutMs = 20000 } = {}) {
    this.url = url;
    this.resolvedUrl = null;
    this.maxCachedPages = maxCachedPages;
    this.timeoutMs = timeoutMs;
    this.cache = new Map();
    this.inflight = new Map();
    this.semaphore = new Semaphore(concurrency);
    this.ready = null;
  }

  async fetchRange(start, end, attempt = 0) {
    const target = this.resolvedUrl || this.url;
    let response;
    try {
      response = await this.semaphore.run(() =>
        fetch(target, {
          headers: { Range: `bytes=${start}-${end}`, "User-Agent": USER_AGENT },
          signal: AbortSignal.timeout(this.timeoutMs)
        })
      );
    } catch (error) {
      // Network errors (connection reset, DNS, timeout): retry with backoff, re-resolving the URL.
      if (attempt < 3) {
        this.resolvedUrl = null;
        await new Promise((resolve) => setTimeout(resolve, 750 * (attempt + 1)));
        return this.fetchRange(start, end, attempt + 1);
      }
      throw new Error(`Remote database unreachable: ${error.cause?.code || error.message}`);
    }
    if (response.status === 206) {
      if (!this.resolvedUrl && response.url) this.resolvedUrl = response.url;
      return Buffer.from(await response.arrayBuffer());
    }
    // Never download the whole file if a server ignores the Range header.
    await response.body?.cancel().catch(() => {});
    if (attempt < 2 && [401, 403, 408, 410, 429, 500, 502, 503, 504].includes(response.status)) {
      this.resolvedUrl = null; // signed CDN URLs expire; resolve again
      await new Promise((resolve) => setTimeout(resolve, 500 * (attempt + 1)));
      return this.fetchRange(start, end, attempt + 1);
    }
    throw new Error(`Remote database range request failed (HTTP ${response.status}).`);
  }

  open() {
    if (!this.ready) {
      this.ready = (async () => {
        const header = await this.fetchRange(0, 99);
        if (header.subarray(0, 16).toString("latin1") !== "SQLite format 3\u0000") {
          throw new Error("Remote file is not an SQLite database.");
        }
        const rawPageSize = header.readUInt16BE(16);
        this.pageSize = rawPageSize === 1 ? 65536 : rawPageSize;
        this.usable = this.pageSize - header[20];
        this.pageCount = header.readUInt32BE(28);
        if (header.readUInt32BE(56) !== 1) throw new Error("Only UTF-8 SQLite databases are supported.");
        this.schema = await this.readSchema();
      })().catch((error) => {
        this.ready = null;
        throw error;
      });
    }
    return this.ready;
  }

  remember(pageNo, buf) {
    this.cache.set(pageNo, buf);
    if (this.cache.size > this.maxCachedPages) this.cache.delete(this.cache.keys().next().value);
  }

  async getPage(pageNo, readahead = 1) {
    if (pageNo < 1 || (this.pageCount && pageNo > this.pageCount)) throw new Error(`Page ${pageNo} is out of range.`);
    const cached = this.cache.get(pageNo);
    if (cached) {
      this.cache.delete(pageNo);
      this.cache.set(pageNo, cached);
      return cached;
    }
    if (this.inflight.has(pageNo)) return this.inflight.get(pageNo);
    const count = Math.max(1, Math.min(readahead, (this.pageCount || pageNo) - pageNo + 1));
    const start = (pageNo - 1) * this.pageSize;
    const promise = this.fetchRange(start, start + count * this.pageSize - 1).then((data) => {
      for (let i = 0; i < count; i++) {
        const slice = data.subarray(i * this.pageSize, (i + 1) * this.pageSize);
        if (slice.length === this.pageSize) this.remember(pageNo + i, slice);
      }
      return this.cache.get(pageNo) || data.subarray(0, this.pageSize);
    }).finally(() => {
      for (let i = 0; i < count; i++) this.inflight.delete(pageNo + i);
    });
    for (let i = 1; i < count; i++) {
      const derived = promise.then(() => this.getPage(pageNo + i));
      derived.catch(() => {}); // callers who await it still see the error; nobody awaiting must not crash the process
      this.inflight.set(pageNo + i, derived);
    }
    this.inflight.set(pageNo, promise);
    return promise;
  }

  parsePage(buf, pageNo) {
    const off = pageNo === 1 ? 100 : 0;
    const type = buf[off];
    const cellCount = buf.readUInt16BE(off + 3);
    const interior = type === 2 || type === 5;
    const headerLength = interior ? 12 : 8;
    const cells = [];
    for (let i = 0; i < cellCount; i++) cells.push(buf.readUInt16BE(off + headerLength + 2 * i));
    return { type, cells, rightmost: interior ? buf.readUInt32BE(off + 8) : 0 };
  }

  // Returns the full payload of a cell, following overflow pages when needed.
  async readPayload(buf, pos, payloadSize, kind, { allowOverflow = true, localOnly = false } = {}) {
    const U = this.usable;
    const X = kind === "table" ? U - 35 : Math.floor(((U - 12) * 64) / 255) - 23;
    if (payloadSize <= X) return buf.subarray(pos, pos + payloadSize);
    if (!allowOverflow) return null;
    const M = Math.floor(((U - 12) * 32) / 255) - 23;
    const K = M + ((payloadSize - M) % (U - 4));
    const local = K <= X ? K : M;
    if (localOnly) return buf.subarray(pos, pos + local);
    const parts = [buf.subarray(pos, pos + local)];
    let remaining = payloadSize - local;
    let next = buf.readUInt32BE(pos + local);
    while (remaining > 0 && next) {
      const page = await this.getPage(next, 8); // overflow chains are usually contiguous
      const take = Math.min(remaining, U - 4);
      parts.push(page.subarray(4, 4 + take));
      remaining -= take;
      next = page.readUInt32BE(0);
    }
    return Buffer.concat(parts);
  }

  async readSchema() {
    const rows = [];
    await this.scanTable(1, (values) => {
      rows.push({ type: values[0], name: values[1], tableName: values[2], rootPage: values[3], sql: values[4] || "" });
    });
    return rows;
  }

  async scanTable(rootPage, onRow) {
    const page = await this.getPage(rootPage);
    const { type, cells, rightmost } = this.parsePage(page, rootPage);
    if (type === 13) {
      for (const ptr of cells) {
        const [size, a] = readVarint(page, ptr);
        const [, b] = readVarint(page, ptr + a);
        onRow(decodeRecord(await this.readPayload(page, ptr + a + b, size, "table")));
      }
    } else if (type === 5) {
      for (const ptr of cells) await this.scanTable(page.readUInt32BE(ptr), onRow);
      await this.scanTable(rightmost, onRow);
    }
  }

  // With { localOnly: true } only the on-page part of the row is read: leading columns are complete
  // when they fit, and the last (large) column may be truncated. Avoids fetching overflow pages.
  async getRow(rootPage, rowid, { localOnly = false } = {}) {
    let pageNo = rootPage;
    for (let depth = 0; depth < 32; depth++) {
      const page = await this.getPage(pageNo);
      const { type, cells, rightmost } = this.parsePage(page, pageNo);
      if (type === 13) {
        for (const ptr of cells) {
          const [size, a] = readVarint(page, ptr);
          const [id, b] = readVarint(page, ptr + a);
          if (id === rowid) return decodeRecord(await this.readPayload(page, ptr + a + b, size, "table", { localOnly }));
        }
        return null;
      }
      if (type !== 5) throw new Error(`Unexpected page type ${type} in table b-tree.`);
      let child = rightmost;
      for (const ptr of cells) {
        const [key] = readVarint(page, ptr + 4);
        if (rowid <= key) {
          child = page.readUInt32BE(ptr);
          break;
        }
      }
      pageNo = child;
    }
    throw new Error("Table b-tree is too deep.");
  }

  // Finds rowids of index entries whose first column equals `target` (BINARY collation).
  async findInIndex(rootPage, target, limit = 20) {
    const targetBytes = Buffer.from(target, "utf8");
    const compare = (value) => {
      if (value === null || typeof value === "number") return -1;
      if (Buffer.isBuffer(value)) return 1;
      return Buffer.compare(Buffer.from(value, "utf8"), targetBytes);
    };
    const rowids = [];
    const visit = async (pageNo) => {
      const page = await this.getPage(pageNo);
      const { type, cells, rightmost } = this.parsePage(page, pageNo);
      if (type !== 2 && type !== 10) throw new Error(`Unexpected page type ${type} in index b-tree.`);
      for (const ptr of cells) {
        const interior = type === 2;
        const start = interior ? ptr + 4 : ptr;
        const [size, a] = readVarint(page, start);
        const record = decodeRecord(await this.readPayload(page, start + a, size, "index"));
        const cmp = compare(record[0]);
        if (interior && cmp >= 0 && (await visit(page.readUInt32BE(ptr)))) return true;
        if (cmp === 0) {
          rowids.push(record[record.length - 1]);
          if (rowids.length >= limit) return true;
        } else if (cmp > 0) {
          return true;
        }
      }
      return type === 2 ? visit(rightmost) : false;
    };
    await visit(rootPage);
    return rowids;
  }

  // Samples complete rows from random table leaf pages (used to build training data).
  async sampleRows(tableRootPage, { chunks = 20, pagesPerChunk = 16, onRow }) {
    let rows = 0;
    const tasks = Array.from({ length: chunks }, async () => {
      const startPage = 2 + Math.floor(Math.random() * (this.pageCount - pagesPerChunk - 2));
      try {
        await this.getPage(startPage, pagesPerChunk);
      } catch {
        return;
      }
      for (let n = startPage; n < startPage + pagesPerChunk; n++) {
        const page = this.cache.get(n);
        if (!page || page[0] !== 13) continue;
        for (const ptr of this.parsePage(page, n).cells) {
          const [size, a] = readVarint(page, ptr);
          const [, b] = readVarint(page, ptr + a);
          const payload = await this.readPayload(page, ptr + a + b, size, "table", { allowOverflow: false });
          if (!payload) continue;
          try {
            onRow(decodeRecord(payload));
            rows += 1;
          } catch {}
        }
      }
    });
    await Promise.all(tasks);
    return rows;
  }
}
