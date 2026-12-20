import type { DataTable } from "./table";

/*
 * Examples from code. A generator is a JavaScript module exporting `generate({ random, count })`
 * that returns either an array of examples (objects: one key per column) or a string of text.
 * An optional `export const outputs = ["answer"]` names the answer columns; otherwise the last
 * column is the answer. Runs in a worker with a time limit.
 */

export interface GeneratorRequest {
  source: string;
  count: number;
  seed: number;
}

export type Generated = { kind: "table"; table: DataTable } | { kind: "text"; text: string };

export type GeneratorResponse = { ok: true; result: Generated } | { ok: false; error: string };

export const MAX_ROWS = 50_000;
export const MAX_CHARS = 400_000;

function cell(v: unknown): string {
  if (typeof v === "number") return Number.isFinite(v) ? String(Math.round(v * 1e6) / 1e6) : "";
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (v === null || v === undefined) return "";
  return String(v);
}

/** Turns whatever generate() returned into a table or text, or explains what is wrong. */
export function normalizeGenerated(raw: unknown, outputs?: string[]): Generated {
  if (typeof raw === "string") return { kind: "text", text: raw.slice(0, MAX_CHARS) };
  if (!Array.isArray(raw)) throw new Error("generate() must return an array of examples or a string of text.");
  if (!raw.length) throw new Error("generate() returned no examples.");
  const list = raw.slice(0, MAX_ROWS);
  let names: string[];
  let rows: string[][];
  if (Array.isArray(list[0])) {
    const width = Math.max(...list.map((r) => (Array.isArray(r) ? r.length : 0)));
    names = Array.from({ length: width }, (_, j) => `column ${j + 1}`);
    rows = list.map((r) => names.map((_, j) => cell((r as unknown[])[j])));
  } else if (typeof list[0] === "object" && list[0] !== null) {
    const keys = new Set<string>();
    for (const r of list.slice(0, 200)) for (const k of Object.keys(r as object)) keys.add(k);
    names = [...keys];
    rows = list.map((r) => names.map((k) => cell((r as Record<string, unknown>)[k])));
  } else {
    throw new Error("Each example must be an object like { a: 1, b: 2, sum: 3 }.");
  }
  const answer = outputs?.length ? new Set(outputs) : new Set([names[names.length - 1]]);
  return { kind: "table", table: { columns: names.map((name) => ({ name, role: answer.has(name) ? "output" : "input" })), rows } };
}

export function runGenerator(request: GeneratorRequest, timeoutMs = 8000): Promise<Generated> {
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./generator.worker.ts", import.meta.url), { type: "module", name: "generator" });
    const timer = setTimeout(() => {
      worker.terminate();
      reject(new Error(`The code ran for more than ${timeoutMs / 1000} seconds and was stopped.`));
    }, timeoutMs);
    worker.onmessage = (e: MessageEvent<GeneratorResponse>) => {
      clearTimeout(timer);
      worker.terminate();
      if (e.data.ok) resolve(e.data.result);
      else reject(new Error(e.data.error));
    };
    worker.onerror = (e) => {
      clearTimeout(timer);
      worker.terminate();
      reject(new Error(e.message || "The code could not run."));
    };
    worker.postMessage(request);
  });
}

/**
 * Examples as text for a language model: one line per example, inputs then answer. Learning to
 * predict the next token of "3, 4 → 7" is learning to answer.
 */
export function tableToText(table: DataTable): string {
  const ins = table.columns.flatMap((c, i) => (c.role === "input" ? [i] : []));
  const outs = table.columns.flatMap((c, i) => (c.role === "output" ? [i] : []));
  return table.rows.map((r) => `${ins.map((i) => r[i]).join(", ")} → ${outs.map((i) => r[i]).join(", ")}`).join("\n") + "\n";
}
