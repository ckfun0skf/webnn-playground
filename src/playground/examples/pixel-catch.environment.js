/*
 * Pixel catch: the network sees only the screen, like a person looking at it — a ball falling,
 * a paddle at the bottom — never the positions as numbers. The score comes at the end of the
 * game: how many balls it caught.
 */
const WIDTH = 9;
const HEIGHT = 10;

export const playgroundDefinition = {
  id: "pixel-catch",
  name: "Pixel catch",
  version: 1,
  inputSize: WIDTH * HEIGHT,
  outputSize: 3,
  outputLabels: ["Left", "Stay", "Right"],
  screen: { width: WIDTH, height: HEIGHT },
  parameters: [
    { key: "balls", label: "Balls per game", type: "number", default: 12, min: 1, max: 100, step: 1, description: "The game ends after this many balls." },
    { key: "randomSeed", label: "Random seed", type: "randomSeed", default: 5, description: "Where the balls fall: the same for every player in a generation." },
  ],
};

function screen(ball, paddle) {
  const pixels = new Array(WIDTH * HEIGHT).fill(0);
  pixels[ball.y * WIDTH + ball.x] = 1;
  for (let dx = -1; dx <= 1; dx += 1) {
    const x = paddle + dx;
    if (x >= 0 && x < WIDTH) pixels[(HEIGHT - 1) * WIDTH + x] = 1;
  }
  return pixels;
}

function draw(ctx, ball, paddle, caught, played, balls) {
  const cells = [{ x: ball.x, y: ball.y, state: "target", label: "●" }];
  for (let dx = -1; dx <= 1; dx += 1) {
    const x = paddle + dx;
    if (x >= 0 && x < WIDTH) cells.push({ x, y: HEIGHT - 1, state: "active" });
  }
  ctx.render({ type: "grid", width: WIDTH, height: HEIGHT, cells, header: ["Pixel catch"], footer: ["Caught: " + caught + " of " + played, "Balls: " + balls] });
}

export async function sessionStart(ctx) {
  const balls = Math.max(1, Number(ctx.config.balls) || 12);
  let paddle = Math.floor(WIDTH / 2);
  let caught = 0;
  let played = 0;
  let ball = { x: Math.floor(ctx.random() * WIDTH), y: 0 };
  while (played < balls && !ctx.signal.aborted) {
    draw(ctx, ball, paddle, caught, played, balls);
    const out = await ctx.network.predict(screen(ball, paddle));
    const move = out.indexOf(Math.max(...out)) - 1;
    paddle = Math.min(WIDTH - 1, Math.max(0, paddle + move));
    ball = { x: ball.x, y: ball.y + 1 };
    if (ball.y === HEIGHT - 1) {
      played += 1;
      if (Math.abs(ball.x - paddle) <= 1) caught += 1;
      ball = { x: Math.floor(ctx.random() * WIDTH), y: 0 };
    }
    if (!(await ctx.step())) break;
  }
  if (ctx.signal.aborted) return;
  draw(ctx, ball, paddle, caught, played, balls);
  // The score only comes once the game is over.
  await ctx.finish({ fitness: caught, metrics: { caught, played } });
}
