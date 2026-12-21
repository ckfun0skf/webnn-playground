// An environment is a module the network plugs into. It decides:
//   • what the network sees  →  the numbers passed to ctx.network.predict(...)
//   • what its outputs do    →  how you use the numbers predict() returns
//   • what counts as good    →  the fitness passed to ctx.finish(...)
// Any module that reports a fitness can be learned by neuroevolution: higher is better.

export const playgroundDefinition = {
  id: "blank",
  name: "Blank playground",
  version: 1,
  inputSize: 3,
  outputSize: 2,
  // Optional names, shown on the live network when you watch the champion play:
  // inputLabels: ["First", "Second", "Third"],
  // outputLabels: ["Yes", "No"],
  parameters: [],
};

export async function sessionStart(ctx) {
  const inputSize = Number(ctx.config.inputSize);
  const outputSize = Number(ctx.config.outputSize);
  let totalError = 0;

  // This example scores the network on three generated observations.
  for (let step = 0; step < 3; step += 1) {
    if (ctx.signal.aborted) return;

    const input = Array.from({ length: inputSize }, (_, index) => (index === step % inputSize ? 1 : 0));
    const target = Array.from({ length: outputSize }, (_, index) => (index === step % outputSize ? 1 : 0));

    const output = await ctx.network.predict(input);
    const error = output.reduce((sum, value, index) => sum + (value - target[index]) ** 2, 0);

    totalError += error;
    ctx.report({ step: step + 1, error, totalError });
    ctx.render({ type: "observation", step: step + 1, input, output, target, error });
    await ctx.yield();
  }

  // The fitness score: how well this network did. Evolution keeps the highest scorers.
  await ctx.finish({
    fitness: 1 / (1 + totalError),
    metrics: { totalError, observations: 3 },
  });
}

export async function sessionEnd(ctx, result) {
  // Optional cleanup after a successful evaluation.
}
