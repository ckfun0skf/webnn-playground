export const playgroundDefinition = {
  id: "cartpole",
  name: "Pole balancing",
  version: 1,
  inputSize: 4,
  outputSize: 2,
  inputLabels: ["Cart position", "Cart speed", "Pole angle", "Pole spin"],
  outputLabels: ["Push left", "Push right"],
  parameters: [
    { key: "maxSteps", label: "Maximum steps", type: "number", default: 500, min: 50, max: 5000, step: 50, description: "A session that balances this long ends with full marks." },
    { key: "randomSeed", label: "Random seed", type: "randomSeed", default: 7, description: "Shared starting wobble for every candidate in a generation." },
  ],
};

// Classic cart-pole physics: push the cart left or right to keep the pole upright.
const GRAVITY = 9.8;
const CART_MASS = 1;
const POLE_MASS = 0.1;
const HALF_POLE = 0.5;
const FORCE = 10;
const DT = 0.02;
const TRACK = 2.4;
const MAX_ANGLE = (12 * Math.PI) / 180;

function physics(s, push) {
  const total = CART_MASS + POLE_MASS;
  const cos = Math.cos(s.angle);
  const sin = Math.sin(s.angle);
  const temp = (push + POLE_MASS * HALF_POLE * s.spin * s.spin * sin) / total;
  const angAcc = (GRAVITY * sin - cos * temp) / (HALF_POLE * (4 / 3 - (POLE_MASS * cos * cos) / total));
  const acc = temp - (POLE_MASS * HALF_POLE * angAcc * cos) / total;
  return { x: s.x + DT * s.v, v: s.v + DT * acc, angle: s.angle + DT * s.spin, spin: s.spin + DT * angAcc };
}

function render(ctx, s, push, steps, done) {
  const W = 360;
  const H = 200;
  const scale = W / (TRACK * 2.4);
  const cx = W / 2 + s.x * scale;
  const ground = H - 46;
  const tipX = cx + Math.sin(s.angle) * HALF_POLE * 2 * scale;
  const tipY = ground - 14 - Math.cos(s.angle) * HALF_POLE * 2 * scale;
  ctx.render({
    type: "canvas",
    width: W,
    height: H,
    background: "#0d1220",
    commands: [
      { op: "line", x1: W / 2 - TRACK * scale, y1: ground + 12, x2: W / 2 + TRACK * scale, y2: ground + 12, color: "#334155", lineWidth: 2 },
      { op: "fillRect", x: cx - 22, y: ground - 14, width: 44, height: 24, color: "#38bdf8" },
      { op: "line", x1: cx, y1: ground - 14, x2: tipX, y2: tipY, color: done ? "#fb7185" : "#fbbf24", lineWidth: 6 },
      { op: "circle", x: tipX, y: tipY, radius: 5, color: done ? "#fb7185" : "#fbbf24" },
      { op: "text", text: push > 0 ? "→" : "←", x: cx, y: ground + 34, color: "#94a3b8", font: "16px sans-serif", align: "center" },
    ],
    footer: ["Steps: " + steps, done ? "Fell" : "Balancing"],
  });
}

export async function sessionStart(ctx) {
  const maxSteps = Math.max(1, Number(ctx.config.maxSteps) || 500);
  const wobble = () => (ctx.random() - 0.5) * 0.1;
  let s = { x: wobble(), v: wobble(), angle: wobble(), spin: wobble() };
  let steps = 0;
  let done = false;
  let centered = 0;
  render(ctx, s, 0, steps, done);

  while (!done && steps < maxSteps && !ctx.signal.aborted) {
    const out = await ctx.network.predict([s.x / TRACK, s.v / 2, s.angle / MAX_ANGLE, s.spin / 2]);
    const push = out[1] > out[0] ? FORCE : -FORCE;
    s = physics(s, push);
    steps += 1;
    centered += 1 - Math.min(1, Math.abs(s.x) / TRACK);
    done = Math.abs(s.x) > TRACK || Math.abs(s.angle) > MAX_ANGLE;
    ctx.report({ steps, angle: s.angle, position: s.x });
    render(ctx, s, push, steps, done);
    if (!(await ctx.step())) break;
  }

  if (ctx.signal.aborted) return;
  // Mostly time balanced; a small bonus for staying near the middle of the track.
  await ctx.finish({ fitness: steps + 0.1 * centered, metrics: { steps, fell: done } });
}
