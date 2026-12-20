/**
 * Tokenizers learned from a text: whole words, and byte-pair encoding (BPE), which starts
 * from single characters and repeatedly merges the most frequent neighbouring pair — the
 * method GPT models use.
 */

export interface Tokenizer {
  vocab: string[];
  encode(text: string): Int32Array;
  decode(ids: ArrayLike<number>): string;
  /** BPE merges in the order they were learned. */
  merges?: [string, string][];
}

/** Splits text into word-like chunks; a word keeps the single space before it. */
export function pretokenize(text: string): string[] {
  return text.match(/ ?[\p{L}\p{N}']+| ?[^\s\p{L}\p{N}]+|\n|[^\S\n]+/gu) ?? [];
}

function charBase(corpus: string): string[] {
  return [...new Set(corpus)].sort();
}

function fromVocab(vocab: string[], encodeChunk: (chunk: string, index: Map<string, number>) => number[], merges?: [string, string][]): Tokenizer {
  const index = new Map(vocab.map((t, i) => [t, i]));
  const cache = new Map<string, number[]>();
  return {
    vocab,
    merges,
    encode: (text) => {
      const out: number[] = [];
      for (const chunk of pretokenize(text)) {
        let ids = cache.get(chunk);
        if (!ids) {
          ids = encodeChunk(chunk, index);
          if (cache.size < 50000) cache.set(chunk, ids);
        }
        for (const id of ids) out.push(id);
      }
      return Int32Array.from(out);
    },
    decode: (ids) => Array.from(ids, (i) => vocab[i] ?? "").join(""),
  };
}

const charsOf = (chunk: string, index: Map<string, number>) => [...chunk].flatMap((c) => (index.has(c) ? [index.get(c)!] : []));

/** The most frequent words, plus every character so unseen words can still be spelled out. */
export function buildWordTokenizer(corpus: string, vocabSize: number): Tokenizer {
  const base = charBase(corpus);
  const counts = new Map<string, number>();
  for (const w of pretokenize(corpus)) if ([...w].length > 1) counts.set(w, (counts.get(w) ?? 0) + 1);
  const words = [...counts.entries()]
    .filter(([, n]) => n > 1)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, Math.max(0, vocabSize - base.length))
    .map(([w]) => w);
  return fromVocab([...base, ...words], (chunk, index) => (index.has(chunk) ? [index.get(chunk)!] : charsOf(chunk, index)));
}

/** Byte-pair encoding over characters, trained until the vocabulary reaches `vocabSize`. */
export function buildBpeTokenizer(corpus: string, vocabSize: number): Tokenizer {
  const base = charBase(corpus);
  const counts = new Map<string, number>();
  for (const w of pretokenize(corpus)) counts.set(w, (counts.get(w) ?? 0) + 1);
  const words = [...counts.entries()].map(([w, n]) => ({ symbols: [...w], n }));
  const vocab = [...base];
  const merges: [string, string][] = [];
  const SEP = "\u0000";

  while (vocab.length < vocabSize) {
    const pairs = new Map<string, number>();
    for (const w of words)
      for (let i = 0; i < w.symbols.length - 1; i += 1) {
        const key = w.symbols[i] + SEP + w.symbols[i + 1];
        pairs.set(key, (pairs.get(key) ?? 0) + w.n);
      }
    let best = "";
    let bestN = 1;
    for (const [k, n] of pairs) if (n > bestN || (n === bestN && best && k < best)) [best, bestN] = [k, n];
    if (!best) break;
    const [a, b] = best.split(SEP) as [string, string];
    const merged = a + b;
    merges.push([a, b]);
    vocab.push(merged);
    for (const w of words) {
      if (w.symbols.length < 2) continue;
      const next: string[] = [];
      for (let i = 0; i < w.symbols.length; i += 1) {
        if (i < w.symbols.length - 1 && w.symbols[i] === a && w.symbols[i + 1] === b) {
          next.push(merged);
          i += 1;
        } else next.push(w.symbols[i]);
      }
      w.symbols = next;
    }
  }

  const rank = new Map(merges.map(([a, b], i) => [a + SEP + b, i]));
  return fromVocab(
    vocab,
    (chunk, index) => {
      let symbols = [...chunk].filter((c) => index.has(c));
      for (;;) {
        let bestI = -1;
        let bestR = Infinity;
        for (let i = 0; i < symbols.length - 1; i += 1) {
          const r = rank.get(symbols[i] + SEP + symbols[i + 1]);
          if (r !== undefined && r < bestR) [bestR, bestI] = [r, i];
        }
        if (bestI < 0) break;
        symbols = [...symbols.slice(0, bestI), symbols[bestI] + symbols[bestI + 1], ...symbols.slice(bestI + 2)];
      }
      return symbols.map((s) => index.get(s)!);
    },
    merges,
  );
}
