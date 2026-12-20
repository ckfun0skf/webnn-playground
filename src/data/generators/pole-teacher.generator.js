// A hand-written rule for the Pole balancing environment, turned into examples.
// The inputs are the same four numbers that environment gives its network, so a network
// trained on these can be saved to the library and evolved further in Neuroevolution.
export const outputs = ["push"];

export function generate({ random, count }) {
  const rows = [];
  for (let i = 0; i < count; i++) {
    const position = random() * 2 - 1; // cart position, -1 … 1
    const speed = random() * 2 - 1; // cart speed
    const angle = random() * 2 - 1; // pole tilt, -1 … 1 (fallen at ±1)
    const spin = random() * 2 - 1; // how fast the pole is tipping
    // Push toward the side the pole is falling to; nudge back toward the center.
    const push = angle + 0.5 * spin + 0.05 * position + 0.1 * speed > 0 ? "right" : "left";
    rows.push({ position, speed, angle, spin, push });
  }
  return rows;
}
