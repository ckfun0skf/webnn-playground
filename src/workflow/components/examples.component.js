/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Examples",
  category: "data",
  summary: "A table of examples: questions go in, and the answers are what to learn.",
  inputs: [],
  outputs: [
    { name: "questions", type: "vectors", label: "Questions" },
    { name: "answers", type: "targets", label: "Answers" },
  ],
  props: {
    table: { kind: "source", source: "table", label: "Table", default: "sample:exam" },
  },
  create({ data, nn }) {
    const table = data.table;
    if (!table) throw new Error("Pick a table of examples.");
    const p = nn.table.prepare(table);
    if (p.n < 2) throw new Error("This table has fewer than 2 usable rows.");
    const classes = p.target.kind === "category";
    const labels = classes ? p.target.categories : p.target.columns.map((c) => c.name);
    const names = p.features.map((f) => f.name);
    return {
      outputs: {
        questions: { size: p.inDim, labels: names },
        answers: { kind: classes ? "classes" : "numbers", size: labels.length, labels },
      },
      info: [`${p.n} examples`, `${names.join(", ")} → ${classes ? p.target.name : labels.join(", ")}`],
      ask: names.join(", "),
      // A random batch of rows: the questions as numbers, and their answers.
      sample(batch, random) {
        const x = new Float32Array(batch * p.inDim);
        const cls = new Int32Array(batch);
        const num = new Float32Array(classes ? 0 : batch * p.outDim);
        for (let b = 0; b < batch; b += 1) {
          const i = Math.floor(random() * p.n);
          x.set(p.x.subarray(i * p.inDim, (i + 1) * p.inDim), b * p.inDim);
          if (classes) cls[b] = p.yClass[i];
          else num.set(p.yValue.subarray(i * p.outDim, (i + 1) * p.outDim), b * p.outDim);
        }
        return {
          questions: nn.tensor(x, [batch, p.inDim]),
          answers: classes ? { kind: "classes", classes: cls } : { kind: "numbers", numbers: nn.tensor(num, [batch, p.outDim]) },
        };
      },
      // "7.5, 8" → the questions, in the order of the columns.
      encode(text) {
        const parts = text.split(",").map((s) => s.trim());
        const row = [];
        p.features.forEach((f, j) => (row[f.column] = parts[j] ?? ""));
        const x = new Float32Array(p.inDim);
        if (parts.length < names.length || !nn.table.encodeInto(p, row, x)) throw new Error(`Type ${names.join(", ")}, separated by commas.`);
        return { questions: nn.tensor(x, [1, p.inDim]) };
      },
      decode(out) {
        const d = nn.table.decode(p, out);
        if (d.kind === "category") return `${d.label} (${Math.round(d.probs[d.best] * 100)}% sure)`;
        return d.values.map((v) => `${v.name} ≈ ${Number(v.value.toFixed(2))}`).join(", ");
      },
    };
  },
};
