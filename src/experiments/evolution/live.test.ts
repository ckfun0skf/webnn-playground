import { describe, expect, it } from "vitest";
import { predictMLP, traceMLP } from "../../core/engine";
import { createMLP } from "../../core/model";
import { createSeededRandom } from "../../playground/runtime/random";
import { PLAYGROUND_TEMPLATES } from "../../playground/templates";
import { dimensionsOf, labelsOf } from "./store";

describe("watching the champion", () => {
  it("traces every layer, ending in the network's own prediction", () => {
    const network = createMLP({
      name: "t",
      inputSize: 3,
      layers: [
        { units: 4, activation: "tanh" },
        { units: 2, activation: "linear" },
      ],
      random: createSeededRandom(1),
    });
    const input = [0.5, -1, 0.25];
    const trace = traceMLP(network, input);
    expect(trace.map((l) => l.length)).toEqual([3, 4, 2]);
    expect(trace[0]).toEqual(input);
    trace.at(-1)!.forEach((v, i) => expect(v).toBeCloseTo(predictMLP(network, input)[i], 10));
  });

  it("reads the names each built-in environment gives its inputs and outputs", () => {
    for (const id of ["snake", "cartpole", "seeker"]) {
      const t = PLAYGROUND_TEMPLATES.find((x) => x.id === id)!;
      const dims = dimensionsOf(t.source, id);
      const labels = labelsOf(t.source, dims);
      expect(labels.inputs).toHaveLength(dims.inputSize);
      expect(labels.outputs).toHaveLength(dims.outputSize);
    }
    expect(labelsOf(PLAYGROUND_TEMPLATES.find((x) => x.id === "snake")!.source, { inputSize: 11, outputSize: 3 }).outputs).toEqual(["Go straight", "Turn right", "Turn left"]);
  });

  it("ignores names that do not match the network's size", () => {
    const source = 'export const playgroundDefinition = { inputSize: 2, outputSize: 1, inputLabels: ["a"], outputLabels: [\'yes\'] };';
    expect(labelsOf(source, { inputSize: 2, outputSize: 1 })).toEqual({ inputs: undefined, outputs: ["yes"] });
    const blank = PLAYGROUND_TEMPLATES.find((x) => x.id === "blank")!.source;
    expect(labelsOf(blank, dimensionsOf(blank, "blank"))).toEqual({ inputs: undefined, outputs: undefined });
  });
});
