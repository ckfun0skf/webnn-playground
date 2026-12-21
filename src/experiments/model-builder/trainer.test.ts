import { describe, expect, it } from "vitest";
import "../../core/optim";
import "../../core/nn";
import { looksLikeHeader, parseCsv, toCsv } from "../../data/csv";
import { detectKind, hasErrors, prepare, validate, type DataTable } from "../../data/table";
import { samples } from "../../data/samples";
import { recommendHidden, split, TabularTrainer } from "./trainer";

describe("csv", () => {
  it("round-trips quoting, delimiters and line endings", () => {
    const rows = [
      ["name", "note"],
      ["a, b", 'say "hi"'],
      ["multi\nline", " padded "],
    ];
    expect(parseCsv(toCsv(rows))).toEqual(rows);
    expect(parseCsv("x;y\r\n1;2\r\n")).toEqual([
      ["x", "y"],
      ["1", "2"],
    ]);
    expect(parseCsv("\ufeffa\tb\n1\t2")).toEqual([
      ["a", "b"],
      ["1", "2"],
    ]);
  });

  it("recognizes a header row", () => {
    expect(looksLikeHeader([["size", "price"], ["10", "20"]])).toBe(true);
    expect(looksLikeHeader([["1", "2"], ["3", "4"]])).toBe(false);
  });
});

describe("table", () => {
  const table: DataTable = {
    columns: [
      { name: "x", role: "input" },
      { name: "color", role: "input" },
      { name: "label", role: "output" },
    ],
    rows: [
      ["1", "red", "yes"],
      ["2", "blue", "no"],
      ["", "red", "yes"],
      ["4", "green", "no"],
    ],
  };

  it("detects kinds, skips incomplete rows and one-hot encodes categories", () => {
    expect(detectKind(table, 0)).toBe("number");
    expect(detectKind(table, 1)).toBe("category");
    const p = prepare(table);
    expect(p.task).toBe("classification");
    expect(p.n).toBe(3);
    expect(p.skipped).toBe(1);
    expect(p.inDim).toBe(1 + 3);
    expect(p.outDim).toBe(2);
    expect(Array.from(p.x.subarray(1, 4))).toEqual([0, 0, 1]); // blue, green, red → red
  });

  it("reports what blocks training", () => {
    expect(hasErrors(validate(table))).toBe(false);
    const noOutput = { ...table, columns: table.columns.map((c) => ({ ...c, role: "input" as const })) };
    expect(validate(noOutput).map((i) => i.message).join()).toMatch(/output/);
  });
});

describe("trainer", () => {
  it("splits deterministically and keeps both sides non-empty", () => {
    const a = split(10, 0.2, 1);
    expect(a.test.length).toBe(2);
    expect(split(10, 0.2, 1)).toEqual(a);
    expect(split(2, 0.5, 1).train.length).toBe(1);
  });

  it("learns the fruit sample", () => {
    const data = prepare(samples.find((s) => s.id === "fruit")!.build());
    const t = new TabularTrainer(data, { hidden: recommendHidden(data, data.n), optimizer: "adam", learningRate: 0.01, batchSize: 16, holdout: 0.2, seed: 1 });
    for (let i = 0; i < 60 * 10; i += 1) t.step();
    expect(t.score(t.test).accuracy).toBeGreaterThan(0.8);
    const p = t.predictRow(["120", "3.4", "yellow", ""]);
    expect(p?.kind === "category" && p.label).toBe("banana");
  });

  it("learns the house-price sample in the original units", () => {
    const data = prepare(samples.find((s) => s.id === "houses")!.build());
    const t = new TabularTrainer(data, { hidden: recommendHidden(data, data.n), optimizer: "adam", learningRate: 0.01, batchSize: 16, holdout: 0.2, seed: 1 });
    for (let i = 0; i < 80 * 12; i += 1) t.step();
    const err = t.score(t.test).meanError[0];
    expect(err).toBeLessThan(60);
  });
});
