export const playgroundDefinition = {
  id: "seeker",
  name: "Target seeker",
  version: 1,
  inputSize: 6,
  outputSize: 2,
  inputLabels: ["Target to the right", "Target ahead", "Target distance", "Room front-left", "Room ahead", "Room front-right"],
  outputLabels: ["Turn right", "Turn left"],
  parameters: [
    { key: "maxSteps", label: "Maximum steps", type: "number", default: 400, min: 50, max: 5000, step: 50, description: "Length of one session." },
    { key: "randomSeed", label: "Random seed", type: "randomSeed", default: 3, description: "Shared target positions for every candidate in a generation." },
  ],
};

// A small vehicle drives at constant speed; the network steers it to collect targets
// without touching the walls. Inputs: direction to the target, its distance, three wall feelers.
const SIZE = 100;
const SPEED = 1.2;
const TURN = 0.18;
const REACH = 5;
const FEELER = 22;

function wallDistance(x, y, heading) {
  const dx = Math.cos(heading);
  const dy = Math.sin(heading);
  let best = FEELER;
  if (dx > 0) best = Math.min(best, (SIZE - x) / dx);
  if (dx < 0) best = Math.min(best, -x / dx);
  if (dy > 0) best = Math.min(best, (SIZE - y) / dy);
  if (dy < 0) best = Math.min(best, -y / dy);
  return best / FEELER;
}

function newTarget(ctx) {
  return { x: 12 + ctx.random() * (SIZE - 24), y: 12 + ctx.random() * (SIZE - 24) };
}

function render(ctx, car, target, score, steps, crashed) {
  const k = 2.4;
  const nose = { x: car.x + Math.cos(car.heading) * 5, y: car.y + Math.sin(car.heading) * 5 };
  ctx.render({
    type: "canvas",
    width: SIZE * k,
    height: SIZE * k,
    background: "#0d1220",
    commands: [
      { op: "strokeRect", x: 1, y: 1, width: SIZE * k - 2, height: SIZE * k - 2, color: "#334155", lineWidth: 2 },
      ...car.trail.map((p, i) => ({ op: "circle", x: p.x * k, y: p.y * k, radius: 1.5, color: `rgba(56,189,248,${(i / car.trail.length) * 0.6})` })),
      { op: "circle", x: target.x * k, y: target.y * k, radius: REACH * k * 0.6, color: "#fbbf24" },
      { op: "circle", x: car.x * k, y: car.y * k, radius: 7, color: crashed ? "#fb7185" : "#38bdf8" },
      { op: "line", x1: car.x * k, y1: car.y * k, x2: nose.x * k, y2: nose.y * k, color: "#e2e8f0", lineWidth: 3 },
    ],
    footer: ["Targets: " + score, "Steps: " + steps, crashed ? "Crashed" : "Driving"],
  });
}

export async function sessionStart(ctx) {
  const maxSteps = Math.max(1, Number(ctx.config.maxSteps) || 400);
  const car = { x: SIZE / 2, y: SIZE / 2, heading: ctx.random() * Math.PI * 2, trail: [] };
  let target = newTarget(ctx);
  let score = 0;
  let steps = 0;
  let crashed = false;
  let closest = Infinity;
  render(ctx, car, target, score, steps, crashed);

  while (!crashed && steps < maxSteps && !ctx.signal.aborted) {
    const angle = Math.atan2(target.y - car.y, target.x - car.x) - car.heading;
    const distance = Math.hypot(target.x - car.x, target.y - car.y);
    const out = await ctx.network.predict([
      Math.sin(angle),
      Math.cos(angle),
      distance / SIZE,
      wallDistance(car.x, car.y, car.heading - 0.6),
      wallDistance(car.x, car.y, car.heading),
      wallDistance(car.x, car.y, car.heading + 0.6),
    ]);
    car.heading += Math.max(-1, Math.min(1, out[0] - out[1])) * TURN;
    car.x += Math.cos(car.heading) * SPEED;
    car.y += Math.sin(car.heading) * SPEED;
    car.trail.push({ x: car.x, y: car.y });
    if (car.trail.length > 40) car.trail.shift();
    steps += 1;
    crashed = car.x < 0 || car.y < 0 || car.x > SIZE || car.y > SIZE;
    const d = Math.hypot(target.x - car.x, target.y - car.y);
    closest = Math.min(closest, d);
    if (d < REACH) {
      score += 1;
      target = newTarget(ctx);
      closest = Infinity;
    }
    ctx.report({ score, steps, crashed });
    render(ctx, car, target, score, steps, crashed);
    if (!(await ctx.step())) break;
  }

  if (ctx.signal.aborted) return;
  // Targets dominate; getting close to the current one breaks ties early on.
  const approach = Number.isFinite(closest) ? 0.9 * (1 - Math.min(1, closest / SIZE)) : 0;
  await ctx.finish({ fitness: score + approach, metrics: { score, steps, crashed } });
}
