import { Dna } from "lucide-react";
import { navigate } from "../../app/router";
import { assetActions } from "../../library/actions";
import { PLAYGROUND_TEMPLATES } from "../../playground/templates";

/* What Neuroevolution can do with library assets. */

const fitsSomeEnvironment = (inputs?: number, outputs?: number) => PLAYGROUND_TEMPLATES.some((t) => t.inputSize === inputs && t.outputSize === outputs);

assetActions.register({
  id: "evolution-seed",
  label: "Evolve from it",
  icon: Dna,
  kinds: ["network"],
  applies: (m) => m.format === "mlp" && !m.encoded && fitsSomeEnvironment(m.inputs, m.outputs),
  run: async (a) => {
    if (a.kind !== "network" || a.body.format !== "mlp") return;
    const [{ useEvo, dimensionsOf }, { loadRawNetwork }] = await Promise.all([import("./store"), import("./library")]);
    const seed = await loadRawNetwork(a.id);
    if (!seed) return;
    const s = useEvo.getState();
    const env = a.body.environment;
    const current = dimensionsOf(s.source, s.template);
    const fitsCurrent = current.inputSize === seed.network.inputSize && current.outputSize === seed.network.layers.at(-1)!.units;
    if (env) {
      const t = PLAYGROUND_TEMPLATES.find((x) => x.id === env.template) ?? PLAYGROUND_TEMPLATES[0];
      s.set({ template: t.id, source: env.source, envParams: Object.fromEntries(t.parameters.map((p) => [p.key, Number(p.default)])) });
    } else if (!fitsCurrent) {
      const t = PLAYGROUND_TEMPLATES.find((x) => x.inputSize === seed.network.inputSize && x.outputSize === seed.network.layers.at(-1)!.units)!;
      s.set({ template: t.id, source: t.source, envParams: Object.fromEntries(t.parameters.map((p) => [p.key, Number(p.default)])) });
    }
    s.set({ seed, view: "population" });
    navigate("evolution");
  },
});

assetActions.register({
  id: "evolution-environment",
  label: "Evolve agents in it",
  icon: Dna,
  kinds: ["code"],
  applies: (m) => m.role === "environment",
  run: async (a) => {
    if (a.kind !== "code") return;
    const { useEvo } = await import("./store");
    const t = PLAYGROUND_TEMPLATES.find((x) => x.id === a.body.template) ?? PLAYGROUND_TEMPLATES[0];
    useEvo.getState().set({ template: t.id, source: a.body.source, envParams: Object.fromEntries(t.parameters.map((p) => [p.key, Number(p.default)])), seed: null, view: "population" });
    navigate("evolution");
  },
});
