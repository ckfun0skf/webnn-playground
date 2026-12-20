/**
 * Tabular datasets for supervised learning: a table of text cells whose columns are marked as
 * inputs or outputs. `prepare` turns it into numeric training tensors (standardized numbers,
 * one-hot categories) and keeps the encoders needed to read new rows and explain predictions.
 */

export type Role = "input" | "output" | "ignore";
export type ColumnKind = "number" | "category";

export interface DataColumn {
  name: string;
  role: Role;
  /** Forces how values are read; detected from the data when absent. */
  kind?: ColumnKind;
}

export interface DataTable {
  columns: DataColumn[];
  rows: string[][];
}

export type Task = "classification" | "regression";

export const parseNumber = (s: string | undefined): number | null => {
  const t = (s ?? "").trim();
  if (t === "") return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : null;
};

const isEmpty = (s: string | undefined) => (s ?? "").trim() === "";

/** Detected kind: numbers when every non-empty cell parses as a number. */
export function detectKind(table: DataTable, col: number): ColumnKind {
  let seen = 0;
  for (const r of table.rows) {
    if (isEmpty(r[col])) continue;
    if (parseNumber(r[col]) === null) return "category";
    seen += 1;
  }
  return seen ? "number" : "category";
}

export const kindOf = (table: DataTable, col: number): ColumnKind => table.columns[col].kind ?? detectKind(table, col);

export function distinctValues(table: DataTable, col: number): string[] {
  const set = new Set<string>();
  for (const r of table.rows) if (!isEmpty(r[col])) set.add(r[col].trim());
  return [...set].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
}

/* ------------------------------------------------------------------ */
/* Validation                                                          */
/* ------------------------------------------------------------------ */

export interface Issue {
  level: "error" | "warning";
  message: string;
}

export function validate(table: DataTable): Issue[] {
  const issues: Issue[] = [];
  const inputs = table.columns.flatMap((c, i) => (c.role === "input" ? [i] : []));
  const outputs = table.columns.flatMap((c, i) => (c.role === "output" ? [i] : []));
  if (!table.rows.length) issues.push({ level: "error", message: "Add some examples to the table." });
  if (!inputs.length) issues.push({ level: "error", message: "Mark at least one column as an input." });
  if (!outputs.length) issues.push({ level: "error", message: "Mark the column you want to predict as the output." });
  const categoryOutputs = outputs.filter((c) => kindOf(table, c) === "category");
  if (outputs.length > 1 && categoryOutputs.length) {
    issues.push({ level: "error", message: "Predict either one category column, or one or more number columns — not a mix." });
  }
  if (outputs.length === 1 && categoryOutputs.length === 1 && distinctValues(table, outputs[0]).length < 2) {
    issues.push({ level: "error", message: `“${table.columns[outputs[0]].name}” needs at least two different answers to learn from.` });
  }
  for (const c of inputs) {
    if (kindOf(table, c) === "category" && distinctValues(table, c).length > 50) {
      issues.push({ level: "warning", message: `“${table.columns[c].name}” has many different text values; it works best with numbers or a few categories.` });
    }
  }
  const used = [...inputs, ...outputs];
  const incomplete = table.rows.filter((r) => used.some((c) => isEmpty(r[c]) || (kindOf(table, c) === "number" && parseNumber(r[c]) === null))).length;
  if (incomplete && used.length) {
    issues.push({ level: incomplete === table.rows.length ? "error" : "warning", message: `${incomplete} row${incomplete === 1 ? " has" : "s have"} empty or unreadable cells and will be skipped.` });
  }
  return issues;
}

export const hasErrors = (issues: Issue[]) => issues.some((i) => i.level === "error");

/* ------------------------------------------------------------------ */
/* Encoding                                                            */
/* ------------------------------------------------------------------ */

export type InputFeature =
  | { kind: "number"; column: number; name: string; mean: number; std: number; min: number; max: number }
  | { kind: "category"; column: number; name: string; categories: string[] };

export type Target =
  | { kind: "category"; column: number; name: string; categories: string[] }
  | { kind: "number"; columns: { column: number; name: string; mean: number; std: number }[] };

/** The encoders, separate from the data so a trained model can be saved and reused. */
export interface Encoding {
  task: Task;
  features: InputFeature[];
  target: Target;
  inDim: number;
  outDim: number;
}

export interface Prepared extends Encoding {
  n: number;
  x: Float32Array;
  /** Class index per row (classification). */
  yClass: Int32Array;
  /** Standardized targets, n × outDim (regression). */
  yValue: Float32Array;
  /** Table row each example came from. */
  rowIndex: Int32Array;
  skipped: number;
}

function stats(values: number[]) {
  const mean = values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);
  const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, values.length);
  const std = Math.sqrt(variance) || 1;
  return { mean, std, min: Math.min(...values), max: Math.max(...values) };
}

export function prepare(table: DataTable): Prepared {
  const inputs = table.columns.flatMap((c, i) => (c.role === "input" ? [i] : []));
  const outputs = table.columns.flatMap((c, i) => (c.role === "output" ? [i] : []));
  const used = [...inputs, ...outputs];
  const kinds = table.columns.map((_, i) => kindOf(table, i));
  const usable = table.rows.flatMap((r, i) => (used.every((c) => !isEmpty(r[c]) && (kinds[c] === "category" || parseNumber(r[c]) !== null)) ? [i] : []));

  const features: InputFeature[] = inputs.map((c) => {
    const name = table.columns[c].name;
    if (kinds[c] === "number") return { kind: "number", column: c, name, ...stats(usable.map((i) => parseNumber(table.rows[i][c])!)) };
    return { kind: "category", column: c, name, categories: [...new Set(usable.map((i) => table.rows[i][c].trim()))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) };
  });
  const task: Task = outputs.length === 1 && kinds[outputs[0]] === "category" ? "classification" : "regression";
  const target: Target =
    task === "classification"
      ? { kind: "category", column: outputs[0], name: table.columns[outputs[0]].name, categories: [...new Set(usable.map((i) => table.rows[i][outputs[0]].trim()))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) }
      : { kind: "number", columns: outputs.map((c) => ({ column: c, name: table.columns[c].name, ...stats(usable.map((i) => parseNumber(table.rows[i][c])!)) })) };

  const encoding: Encoding = {
    task,
    features,
    target,
    inDim: features.reduce((a, f) => a + (f.kind === "number" ? 1 : f.categories.length), 0),
    outDim: target.kind === "category" ? target.categories.length : target.columns.length,
  };

  const n = usable.length;
  const x = new Float32Array(n * encoding.inDim);
  const yClass = new Int32Array(task === "classification" ? n : 0);
  const yValue = new Float32Array(task === "regression" ? n * encoding.outDim : 0);
  usable.forEach((rowIdx, i) => {
    encodeInto(encoding, table.rows[rowIdx], x, i * encoding.inDim);
    if (target.kind === "category") yClass[i] = target.categories.indexOf(table.rows[rowIdx][target.column].trim());
    else target.columns.forEach((t, j) => (yValue[i * encoding.outDim + j] = (parseNumber(table.rows[rowIdx][t.column])! - t.mean) / t.std));
  });
  return { ...encoding, n, x, yClass, yValue, rowIndex: Int32Array.from(usable), skipped: table.rows.length - n };
}

/** Writes the network input for one table row; returns false when a value cannot be read. */
export function encodeInto(enc: Encoding, row: readonly string[], out: Float32Array, offset = 0): boolean {
  let k = offset;
  for (const f of enc.features) {
    const raw = (row[f.column] ?? "").trim();
    if (f.kind === "number") {
      const v = parseNumber(raw);
      if (v === null) return false;
      out[k++] = (v - f.mean) / f.std;
    } else {
      // Unknown categories encode as all zeros: the network has no evidence either way.
      for (const c of f.categories) out[k++] = c === raw ? 1 : 0;
    }
  }
  return true;
}

export type Prediction =
  | { kind: "category"; probs: number[]; best: number; label: string }
  | { kind: "number"; values: { name: string; value: number }[] };

/** Turns raw network outputs into probabilities or values in the original units. */
export function decode(enc: Encoding, out: ArrayLike<number>): Prediction {
  if (enc.target.kind === "category") {
    const m = Math.max(...Array.from(out));
    const ex = Array.from(out, (v) => Math.exp(v - m));
    const s = ex.reduce((a, b) => a + b, 0);
    const probs = ex.map((v) => v / s);
    const best = probs.indexOf(Math.max(...probs));
    return { kind: "category", probs, best, label: enc.target.categories[best] };
  }
  return { kind: "number", values: enc.target.columns.map((t, j) => ({ name: t.name, value: out[j] * t.std + t.mean })) };
}
