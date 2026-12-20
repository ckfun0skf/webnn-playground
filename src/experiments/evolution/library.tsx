import { useEffect, useState } from "react";
import type { MLPNetwork } from "../../core/model";
import { foldEncoding, shapeOf } from "../../library/convert";
import { loadAsset, uniqueName, useLibrary } from "../../library/store";
import type { NewAsset, Port } from "../../library/types";
import { Select } from "../../ui/controls";

/* Neuroevolution's side of the library: save champions and environments, start from saved networks. */

export const fits = (n: MLPNetwork, dims: { inputSize: number; outputSize: number }) => n.inputSize === dims.inputSize && n.layers.at(-1)?.units === dims.outputSize;

const ports = (n: number, name: string): Port[] => Array.from({ length: n }, (_, i) => ({ name: `${name} ${i + 1}`, kind: "number" }));

export function championAsset(best: { network: MLPNetwork; fitness: number; generation: number }, envName: string, template: string, source: string): NewAsset {
  const n = best.network;
  return {
    kind: "network",
    name: uniqueName(`${envName} champion`, "network"),
    summary: `${shapeOf(n)} · fitness ${Math.round(best.fitness * 10) / 10} in ${envName}`,
    origin: "evolution",
    trained: true,
    format: "mlp",
    inputs: n.inputSize,
    outputs: n.layers.at(-1)!.units,
    metrics: { fitness: best.fitness, generation: best.generation + 1 },
    body: { format: "mlp", network: n, inputs: ports(n.inputSize, "input"), outputs: ports(n.layers.at(-1)!.units, "output"), environment: { template, name: envName, source } },
  };
}

export function environmentAsset(envName: string, source: string, template: string): NewAsset {
  return { kind: "code", name: uniqueName(envName, "code"), summary: `Environment · ${source.split("\n").length} lines`, origin: "design", role: "environment", body: { role: "environment", source, template } };
}

/** Loads a saved network as plain-number weights (folding a table's scaling in when needed). */
export async function loadRawNetwork(id: string): Promise<{ id: string; name: string; network: MLPNetwork } | null> {
  const a = await loadAsset(id);
  if (!a || a.kind !== "network" || a.body.format !== "mlp") return null;
  const network = a.body.encoding ? foldEncoding(a.body.network, a.body.encoding) : a.body.network;
  return { id: a.id, name: a.name, network };
}

/** Choose a saved network with the right number of inputs and outputs to evolve from. */
export function SeedPicker({ inputs, outputs, current, onPick }: { inputs: number; outputs: number; current: string | null; onPick: (seed: { id: string; name: string; network: MLPNetwork }) => void }) {
  const items = useLibrary((s) => s.items);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => void useLibrary.getState().refresh(), []);
  const options = items.filter((i) => i.kind === "network" && i.format === "mlp" && !i.encoded && i.inputs === inputs && i.outputs === outputs && i.id !== current);
  if (!options.length) return null;
  return (
    <>
      <Select
        label="Start from a saved network"
        value=""
        onChange={async (id) => {
          const seed = id ? await loadRawNetwork(id) : null;
          if (seed) onPick(seed);
          else setError("That network could not be loaded.");
        }}
        options={[{ value: "", label: "Choose…" }, ...options.map((o) => ({ value: o.id, label: o.name, hint: o.summary }))]}
      />
      {error && <span className="save-error">{error}</span>}
    </>
  );
}
