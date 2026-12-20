// Examples from code: every example is made by this function.
// generate() returns one object per example; each key becomes a column.
// `outputs` names the answer columns (without it, the last column is the answer).
export const outputs = ["sum"];

export function generate({ random, count }) {
  const rows = [];
  for (let i = 0; i < count; i++) {
    const a = Math.round(random() * 100);
    const b = Math.round(random() * 100);
    rows.push({ a, b, sum: a + b });
  }
  return rows;
}
