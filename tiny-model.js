// AeroSLM: a neural language model written from scratch (no ML libraries).
// Architecture: token embeddings -> concatenated context window -> tanh hidden layer -> softmax.
// Tokens are either characters ("char" mode) or whole words ("word" mode). Word mode can only
// ever output words from its learned vocabulary, so every word it writes is a real word.
// Trained with hand-written backpropagation and the Adam optimizer.

const BOUNDARY = "\n";
const UNKNOWN = "\u0000";
const NO_SPACE_BEFORE = new Set([".", ",", ";", ":", "!", "?", ")", "]", "”", "’", "%"]);
const NO_SPACE_AFTER = new Set(["(", "[", "“", "‘"]);

// Words (with inner apostrophes/hyphens), suffixes like "-ity", or single punctuation marks.
export function tokenizeWords(text) {
  return text.match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*|-[\p{L}]+|\n|[^\s\p{L}\p{N}]/gu) || [];
}

export function detokenizeWords(tokens) {
  let out = "";
  let prev = "";
  for (const token of tokens) {
    if (out && !NO_SPACE_BEFORE.has(token) && !NO_SPACE_AFTER.has(prev)) out += " ";
    out += token;
    prev = token;
  }
  return out;
}

function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function toBase64(arr) {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
}

function fromBase64(text) {
  const buf = Buffer.from(text, "base64");
  return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}

export function cleanText(text) {
  return String(text)
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[\r\t ]+/g, " ")
    .replace(/ *\n+ */g, "\n")
    .trim();
}

export function buildVocab(text, maxSize = 72, mode = "char") {
  const counts = new Map();
  for (const token of mode === "word" ? tokenizeWords(text) : text) counts.set(token, (counts.get(token) || 0) + 1);
  counts.delete(BOUNDARY);
  // Word mode: keep only tokens seen at least twice, so one-off typos and junk never enter the vocabulary.
  const minCount = mode === "word" ? 2 : 1;
  const tokens = [...counts.entries()]
    .filter(([, n]) => n >= minCount)
    .sort((a, b) => b[1] - a[1])
    .slice(0, maxSize - 2)
    .map(([token]) => token);
  return [BOUNDARY, UNKNOWN, ...tokens.sort()]; // index 1 = unknown token
}

export class TinyCharModel {
  constructor({ vocab, context = 12, embed = 24, hidden = 256, mode = "char" }) {
    this.mode = mode;
    this.vocab = vocab;
    this.index = new Map(vocab.map((ch, i) => [ch, i]));
    this.C = context;
    this.D = embed;
    this.H = hidden;
    this.V = vocab.length;
    const inputs = this.C * this.D;
    this.params = {
      emb: Float32Array.from({ length: this.V * this.D }, () => randn() * 0.5),
      W1: Float32Array.from({ length: inputs * this.H }, () => randn() / Math.sqrt(inputs)),
      b1: new Float32Array(this.H),
      W2: Float32Array.from({ length: this.H * this.V }, () => randn() * 0.01),
      b2: new Float32Array(this.V)
    };
    this.steps = 0;
  }

  encode(text) {
    const tokens = this.mode === "word" ? tokenizeWords(text) : text;
    const ids = new Uint16Array(tokens.length);
    let i = 0;
    for (const token of tokens) ids[i++] = this.index.get(token) ?? 1;
    return ids.subarray(0, i);
  }

  // Forward pass for one context; fills x, h, and probs scratch buffers.
  forward(ctx, x, h, probs) {
    const { C, D, H, V } = this;
    const { emb, W1, b1, W2, b2 } = this.params;
    for (let c = 0; c < C; c++) {
      const base = ctx[c] * D;
      for (let d = 0; d < D; d++) x[c * D + d] = emb[base + d];
    }
    h.set(b1);
    const inputs = C * D;
    for (let i = 0; i < inputs; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const row = i * H;
      for (let j = 0; j < H; j++) h[j] += xi * W1[row + j];
    }
    for (let j = 0; j < H; j++) h[j] = Math.tanh(h[j]);
    probs.set(b2);
    for (let j = 0; j < H; j++) {
      const hj = h[j];
      const row = j * V;
      for (let k = 0; k < V; k++) probs[k] += hj * W2[row + k];
    }
    let max = -Infinity;
    for (let k = 0; k < V; k++) if (probs[k] > max) max = probs[k];
    let sum = 0;
    for (let k = 0; k < V; k++) {
      probs[k] = Math.exp(probs[k] - max);
      sum += probs[k];
    }
    for (let k = 0; k < V; k++) probs[k] /= sum;
  }

  initTraining() {
    this.grads = Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, new Float32Array(v.length)]));
    this.adamM = Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, new Float32Array(v.length)]));
    this.adamV = Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, new Float32Array(v.length)]));
    this.scratch = {
      x: new Float32Array(this.C * this.D),
      h: new Float32Array(this.H),
      probs: new Float32Array(this.V),
      dh: new Float32Array(this.H),
      dx: new Float32Array(this.C * this.D),
      ctx: new Uint16Array(this.C)
    };
  }

  // One minibatch of gradient descent. Returns mean cross-entropy loss.
  trainBatch(ids, batchSize, lr) {
    for (const arr of Object.values(this.grads)) arr.fill(0);
    const loss = this.accumulate(ids, batchSize, 1 / batchSize);
    this.adamStep(lr);
    return loss / batchSize;
  }

  // Picks a random position whose target is a known token (the unknown token is never generated).
  pickPosition(ids) {
    const C = this.C;
    let pos = C + Math.floor(Math.random() * (ids.length - C));
    for (let tries = 0; ids[pos] === 1 && tries < 20; tries++) pos = C + Math.floor(Math.random() * (ids.length - C));
    return pos;
  }

  // Adds the gradients of `count` random samples (each weighted by `scale`) into this.grads.
  // Returns the summed loss. Split out of trainBatch so worker threads can share a batch.
  // Same math as accumulateSimple, but processes 4 samples per pass over the big output layer
  // (W2: hidden x vocab), so each weight is read from memory once per 4 samples, not every sample.
  accumulate(ids, count, scale) {
    const { C, D, H, V } = this;
    const { emb, W1, b1, W2, b2 } = this.params;
    const g = this.grads;
    const gW1 = g.W1, gb1 = g.b1, gW2 = g.W2, gb2 = g.b2, gEmb = g.emb;
    const inputs = C * D;
    const s = this.blockScratch || (this.blockScratch = {
      x: new Float32Array(4 * inputs),
      h: new Float32Array(4 * H),
      p: new Float32Array(4 * V),
      dh: new Float32Array(4 * H),
      dx: new Float32Array(4 * inputs),
      ctx: new Uint16Array(4 * C),
      tgt: new Uint16Array(4)
    });
    const { x, h, p, dh, dx, ctx, tgt } = s;
    const V2 = 2 * V, V3 = 3 * V, H2 = 2 * H, H3 = 3 * H, I2 = 2 * inputs, I3 = 3 * inputs;
    let loss = 0;
    for (let n0 = 0; n0 < count; n0 += 4) {
      const nb = Math.min(4, count - n0); // a short last block is padded with weight-0 copies
      for (let b = 0; b < 4; b++) {
        if (b < nb) {
          const pos = this.pickPosition(ids);
          for (let c = 0; c < C; c++) ctx[b * C + c] = ids[pos - C + c];
          tgt[b] = ids[pos];
        } else {
          ctx.copyWithin(b * C, 0, C);
          tgt[b] = tgt[0];
        }
        // Embeddings -> tanh hidden layer (small, done per sample).
        const xo = b * inputs, ho = b * H;
        for (let c = 0; c < C; c++) {
          const base = ctx[b * C + c] * D;
          for (let d = 0; d < D; d++) x[xo + c * D + d] = emb[base + d];
        }
        for (let j = 0; j < H; j++) h[ho + j] = b1[j];
        for (let i = 0; i < inputs; i++) {
          const xi = x[xo + i];
          if (xi === 0) continue;
          const row = i * H;
          for (let j = 0; j < H; j++) h[ho + j] += xi * W1[row + j];
        }
        for (let j = 0; j < H; j++) h[ho + j] = Math.tanh(h[ho + j]);
        p.set(b2, b * V);
      }
      // Output logits for all 4 samples in one sweep over W2 (SIMD kernel when attached).
      if (this.kernel) this.kernel.fwd(W2.byteOffset, p.byteOffset, h.byteOffset, H, V);
      else for (let j = 0; j < H; j++) {
        const row = j * V;
        const h0 = h[j], h1 = h[H + j], h2 = h[H2 + j], h3 = h[H3 + j];
        for (let k = 0; k < V; k++) {
          const w = W2[row + k];
          p[k] += h0 * w;
          p[V + k] += h1 * w;
          p[V2 + k] += h2 * w;
          p[V3 + k] += h3 * w;
        }
      }
      // Softmax, loss, and d(loss)/d(logits) = (probs - onehot) * weight.
      for (let b = 0; b < 4; b++) {
        const o = b * V;
        let max = -Infinity;
        for (let k = 0; k < V; k++) if (p[o + k] > max) max = p[o + k];
        let sum = 0;
        for (let k = 0; k < V; k++) {
          const e = Math.exp(p[o + k] - max);
          p[o + k] = e;
          sum += e;
        }
        const weight = b < nb ? scale : 0;
        const inv = weight / sum;
        if (b < nb) loss -= Math.log(p[o + tgt[b]] / sum + 1e-9);
        for (let k = 0; k < V; k++) p[o + k] *= inv;
        p[o + tgt[b]] -= weight;
      }
      // Backward through W2 for all 4 samples in one sweep (SIMD kernel when attached).
      if (this.kernel) this.kernel.bwd(W2.byteOffset, gW2.byteOffset, p.byteOffset, h.byteOffset, dh.byteOffset, H, V);
      else for (let j = 0; j < H; j++) {
        const row = j * V;
        const h0 = h[j], h1 = h[H + j], h2 = h[H2 + j], h3 = h[H3 + j];
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let k = 0; k < V; k++) {
          const d0 = p[k], d1 = p[V + k], d2 = p[V2 + k], d3 = p[V3 + k];
          gW2[row + k] += h0 * d0 + h1 * d1 + h2 * d2 + h3 * d3;
          const w = W2[row + k];
          a0 += w * d0;
          a1 += w * d1;
          a2 += w * d2;
          a3 += w * d3;
        }
        dh[j] = a0 * (1 - h0 * h0);
        dh[H + j] = a1 * (1 - h1 * h1);
        dh[H2 + j] = a2 * (1 - h2 * h2);
        dh[H3 + j] = a3 * (1 - h3 * h3);
      }
      for (let k = 0; k < V; k++) gb2[k] += p[k] + p[V + k] + p[V2 + k] + p[V3 + k];
      for (let j = 0; j < H; j++) gb1[j] += dh[j] + dh[H + j] + dh[H2 + j] + dh[H3 + j];
      // Backward through W1 for all 4 samples in one sweep.
      for (let i = 0; i < inputs; i++) {
        const x0 = x[i], x1 = x[inputs + i], x2 = x[I2 + i], x3 = x[I3 + i];
        const row = i * H;
        let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (let j = 0; j < H; j++) {
          const e0 = dh[j], e1 = dh[H + j], e2 = dh[H2 + j], e3 = dh[H3 + j];
          gW1[row + j] += x0 * e0 + x1 * e1 + x2 * e2 + x3 * e3;
          const w = W1[row + j];
          a0 += w * e0;
          a1 += w * e1;
          a2 += w * e2;
          a3 += w * e3;
        }
        dx[i] = a0;
        dx[inputs + i] = a1;
        dx[I2 + i] = a2;
        dx[I3 + i] = a3;
      }
      for (let b = 0; b < nb; b++) {
        for (let c = 0; c < C; c++) {
          const base = ctx[b * C + c] * D;
          const xo = b * inputs + c * D;
          for (let d = 0; d < D; d++) gEmb[base + d] += dx[xo + d];
        }
      }
    }
    return loss;
  }

  // The original one-sample-at-a-time version, kept as the reference for testing accumulate().
  accumulateSimple(ids, count, scale) {
    const { C, D, H, V } = this;
    const { W1, W2 } = this.params;
    const g = this.grads;
    // Local references keep the hot loops on typed arrays (no per-iteration property lookups).
    const gW1 = g.W1, gb1 = g.b1, gW2 = g.W2, gb2 = g.b2, gEmb = g.emb;
    const { x, h, probs, dh, dx, ctx } = this.scratch;
    let loss = 0;
    const inputs = C * D;
    for (let n = 0; n < count; n++) {
      // Pick a position whose target is a known token (the unknown token is never generated).
      let pos = C + Math.floor(Math.random() * (ids.length - C));
      for (let tries = 0; ids[pos] === 1 && tries < 20; tries++) pos = C + Math.floor(Math.random() * (ids.length - C));
      for (let c = 0; c < C; c++) ctx[c] = ids[pos - C + c];
      const target = ids[pos];
      this.forward(ctx, x, h, probs);
      loss -= Math.log(probs[target] + 1e-9);

      // d(loss)/d(logits) = probs - onehot(target)
      probs[target] -= 1;
      dh.fill(0);
      for (let j = 0; j < H; j++) {
        const hj = h[j];
        const row = j * V;
        let acc = 0;
        for (let k = 0; k < V; k++) {
          const dl = probs[k] * scale;
          gW2[row + k] += hj * dl;
          acc += W2[row + k] * dl;
        }
        dh[j] = acc * (1 - hj * hj); // through tanh
      }
      for (let k = 0; k < V; k++) gb2[k] += probs[k] * scale;
      for (let j = 0; j < H; j++) gb1[j] += dh[j];
      for (let i = 0; i < inputs; i++) {
        const xi = x[i];
        const row = i * H;
        let acc = 0;
        for (let j = 0; j < H; j++) {
          gW1[row + j] += xi * dh[j];
          acc += W1[row + j] * dh[j];
        }
        dx[i] = acc;
      }
      for (let c = 0; c < C; c++) {
        const base = ctx[c] * D;
        for (let d = 0; d < D; d++) gEmb[base + d] += dx[c * D + d];
      }
    }
    return loss;
  }

  adamStep(lr, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    this.steps += 1;
    const c1 = 1 - beta1 ** this.steps;
    const c2 = 1 - beta2 ** this.steps;
    for (const key of Object.keys(this.params)) {
      const p = this.params[key];
      const grad = this.grads[key];
      const m = this.adamM[key];
      const v = this.adamV[key];
      for (let i = 0; i < p.length; i++) {
        const gi = grad[i];
        if (gi === 0 && m[i] === 0) continue;
        m[i] = beta1 * m[i] + (1 - beta1) * gi;
        v[i] = beta2 * v[i] + (1 - beta2) * gi * gi;
        p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
      }
    }
  }

  evaluate(ids, samples = 2000) {
    const x = new Float32Array(this.C * this.D);
    const h = new Float32Array(this.H);
    const probs = new Float32Array(this.V);
    let loss = 0;
    const count = Math.min(samples, ids.length - this.C);
    const stride = Math.max(1, Math.floor((ids.length - this.C) / count));
    let n = 0;
    for (let pos = this.C; pos < ids.length && n < count; pos += stride) {
      if (ids[pos] === 1) continue; // unknown tokens are never predicted, so don't score them
      this.forward(ids.subarray(pos - this.C, pos), x, h, probs);
      loss -= Math.log(probs[ids[pos]] + 1e-9);
      n++;
    }
    return n ? loss / n : NaN;
  }

  // Samples one token id from `probs`, never the unknown token, restricted to the `topK` most likely.
  sample(probs, { temperature, topK, banned }) {
    const candidates = [];
    for (let k = 0; k < this.V; k++) {
      if (k === 1 || banned.has(k) || probs[k] <= 0) continue;
      candidates.push(k);
    }
    candidates.sort((a, b) => probs[b] - probs[a]);
    const pool = candidates.slice(0, topK);
    const weights = pool.map((k) => Math.pow(probs[k], 1 / temperature));
    let r = Math.random() * weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < pool.length; i++) {
      r -= weights[i];
      if (r <= 0) return pool[i];
    }
    return pool[0] ?? 0;
  }

  generate(prompt = "", { maxChars = 240, maxTokens = 40, temperature = 0.8, topK = 0 } = {}) {
    const x = new Float32Array(this.C * this.D);
    const h = new Float32Array(this.H);
    const probs = new Float32Array(this.V);
    const ctx = new Uint16Array(this.C); // starts as boundary tokens
    const words = this.mode === "word";
    const seed = this.encode(cleanText(prompt).replace(/\n/g, " ")).slice(-this.C);
    ctx.set(seed, this.C - seed.length);
    const out = [];
    const limit = words ? maxTokens : maxChars;
    for (let step = 0; step < limit; step++) {
      this.forward(ctx, x, h, probs);
      const banned = new Set();
      if (words) {
        banned.add(ctx[this.C - 1]); // no immediate word repeats
        if (out.length < 6) banned.add(0); // don't end before a few words
      }
      const next = this.sample(probs, { temperature, topK: topK || this.V, banned });
      if (next === 0) {
        if (!words && out.join("").trim().length <= 20) {
          out.push(" ");
        } else {
          break;
        }
      } else {
        out.push(this.vocab[next]);
        if (words && out.length >= 10 && [".", "!", "?"].includes(this.vocab[next])) break;
      }
      ctx.copyWithin(0, 1);
      ctx[this.C - 1] = next;
    }
    const text = words ? detokenizeWords(out) : out.join("");
    return text.replace(/\s+/g, " ").trim();
  }

  toJSON(extra = {}) {
    return {
      format: "aero-clm-v2",
      config: { context: this.C, embed: this.D, hidden: this.H, mode: this.mode },
      vocab: this.vocab,
      steps: this.steps,
      ...extra,
      params: Object.fromEntries(Object.entries(this.params).map(([k, v]) => [k, toBase64(v)]))
    };
  }

  static fromJSON(data) {
    // v1 files (character-level only) predate the mode setting.
    if (data?.format !== "aero-clm-v2" && data?.format !== "aero-tiny-v1") throw new Error("Not an AeroSLM model file.");
    const model = new TinyCharModel({ vocab: data.vocab, mode: "char", ...data.config });
    for (const [key, value] of Object.entries(data.params)) {
      const arr = fromBase64(value);
      if (arr.length !== model.params[key].length) throw new Error(`Model file is corrupt (${key} has wrong size).`);
      model.params[key] = arr;
    }
    model.steps = data.steps || 0;
    model.meta = { trainedAt: data.trainedAt, validLoss: data.validLoss, corpusChars: data.corpusChars, corpusWords: data.corpusWords };
    return model;
  }
}
