// Is a point inside the circle? A shape the network has to discover from examples.
export const outputs = ["where"];

export function generate({ random, count }) {
  const rows = [];
  for (let i = 0; i < count; i++) {
    const x = random() * 2 - 1;
    const y = random() * 2 - 1;
    const where = x * x + y * y < 0.5 ? "inside" : "outside";
    rows.push({ x, y, where });
  }
  return rows;
}
