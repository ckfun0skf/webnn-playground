import { describe, expect, it } from "vitest";
import { corpora, tokenizers } from "./text";
import { pretokenize } from "./tokenize";

const text = corpora.get("rhymes").generate();

describe("tokenizers", () => {
  it("splits words with their leading space", () => {
    expect(pretokenize("Hi there,\nfriend!")).toEqual(["Hi", " there", ",", "\n", "friend", "!"]);
  });

  it.each(["char", "bpe", "word"])("%s round-trips the corpus", (id) => {
    const t = tokenizers.get(id).build(text, { vocabSize: 300 });
    expect(t.decode(t.encode(text))).toBe(text);
    expect(new Set(t.vocab).size).toBe(t.vocab.length);
  });

  it("BPE learns frequent pairs and shortens the sequence", () => {
    const chars = tokenizers.get("char").build(text);
    const bpe = tokenizers.get("bpe").build(text, { vocabSize: 300 });
    expect(bpe.vocab.length).toBe(300);
    expect(bpe.merges!.length).toBe(300 - chars.vocab.length);
    expect(bpe.encode(text).length).toBeLessThan(chars.encode(text).length * 0.6);
    expect(bpe.vocab).toContain(" the");
  });
});
