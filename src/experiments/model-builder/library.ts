import type { DataTable } from "../../data/table";
import { canFold, loadMlpIntoModule, moduleToMlp, portsOf, shapeOf } from "../../library/convert";
import { uniqueName } from "../../library/store";
import type { Asset, GptBody, MlpBody, NewAsset } from "../../library/types";
import { useWizard } from "./methods";
import { useBuilder } from "./store";
import { configOf, gptClient, useGpt } from "./gpt/store";
import { formatCount, gptParams } from "./gpt/ModelStep";

/* The Model Builder's side of the library: what it saves, and how it reopens what was saved. */

export function datasetAsset(name: string, table: DataTable): NewAsset {
  const ins = table.columns.filter((c) => c.role === "input").length;
  const outs = table.columns.filter((c) => c.role === "output").map((c) => c.name);
  return {
    kind: "dataset",
    name: uniqueName(name || "Examples", "dataset"),
    summary: `${table.rows.length} examples · ${ins} input${ins === 1 ? "" : "s"} → ${outs.join(", ") || "no output yet"}`,
    origin: "design",
    body: { table },
  };
}

export function textAsset(name: string, text: string): NewAsset {
  return { kind: "text", name: uniqueName(name || "Text", "text"), summary: `${text.length.toLocaleString()} characters`, origin: "design", body: { text } };
}

/** The current supervised network: an untrained design, or trained with its scores. */
export function supervisedAsset(): NewAsset {
  const s = useBuilder.getState();
  const t = s.trainer ?? s.ensureTrainer();
  if (!t || !s.table) throw new Error("There is no network yet.");
  const enc = t.data;
  const trained = t.epoch > 0;
  const network = moduleToMlp(t.model, t.settings.hidden, `${s.name} network`);
  const last = t.history.at(-1);
  const score = last ? (t.test.length ? last.test : last.train) : null;
  const metrics: Record<string, number> = { epochs: t.epoch };
  let headline = "";
  if (trained && score) {
    if (enc.task === "classification") {
      metrics.accuracy = score.accuracy;
      headline = ` · ${Math.round(score.accuracy * 100)}% right${t.test.length ? " on held-back examples" : ""}`;
    } else {
      metrics.error = score.meanError[0] ?? score.loss;
      headline = ` · off by ${Math.round((score.meanError[0] ?? 0) * 100) / 100} on average`;
    }
  }
  const { inputs, outputs } = portsOf(enc);
  const body: MlpBody = {
    format: "mlp",
    network,
    inputs,
    outputs,
    encoding: { task: enc.task, features: enc.features, target: enc.target, inDim: enc.inDim, outDim: enc.outDim },
    table: s.table,
    hidden: t.settings.hidden,
    trainedWith: { seed: t.settings.seed, holdout: t.settings.holdout, epochs: t.epoch },
  };
  return {
    kind: "network",
    name: uniqueName(`${s.name || "My"} network`, "network"),
    summary: `${shapeOf(network)}${headline}`,
    origin: trained ? "supervised" : "design",
    trained,
    metrics,
    format: "mlp",
    // Plain-number use needs every input to be a number; categories need the table's encoder.
    encoded: !canFold(enc),
    inputs: canFold(enc) ? enc.features.length : enc.inDim,
    outputs: enc.outDim,
    body,
  };
}

/** Reopens a supervised network in the wizard, ready to use (or keep training). */
export function openSupervised(asset: Asset): void {
  if (asset.kind !== "network" || asset.body.format !== "mlp") return;
  const body = asset.body;
  useWizard.getState().setMethod("supervised");
  if (!body.table || !body.hidden) throw new Error("This network has no examples to open with. Use it from Neuroevolution instead.");
  const w = body.trainedWith;
  useBuilder.setState((s) => ({
    name: asset.name.replace(/ network$/, ""),
    table: body.table!,
    hidden: body.hidden!,
    seed: w?.seed ?? s.seed,
    training: { ...s.training, holdout: w?.holdout ?? s.training.holdout },
    trainer: null,
    running: false,
  }));
  const t = useBuilder.getState().ensureTrainer();
  if (!t) throw new Error("The saved examples have problems; open them from the Examples step.");
  loadMlpIntoModule(t.model, body.network);
  t.epoch = w?.epochs ?? 0;
  t.history.length = 0;
  t.record();
  useBuilder.setState({ step: t.epoch > 0 ? "use" : "network" });
  useBuilder.getState().bump();
}

export async function gptAsset(): Promise<NewAsset> {
  const s = useGpt.getState();
  const { weights, vocab, step } = await gptClient.exportWeights();
  const config = configOf(s);
  const body: GptBody = { format: "gpt", config, text: s.text, textName: s.textName, weights, vocab, steps: step };
  const loss = s.progress.loss.at(-1);
  return {
    kind: "network",
    name: uniqueName(`${s.textName || "Text"} writer`, "network"),
    summary: `GPT · ${s.shape.dim}-d × ${s.shape.layers} layer${s.shape.layers > 1 ? "s" : ""} · ${formatCount(gptParams(s.shape, vocab.length))} numbers · ${step.toLocaleString()} steps`,
    origin: "language",
    trained: step > 0,
    format: "gpt",
    metrics: { steps: step, ...(loss !== undefined && Number.isFinite(loss) ? { loss } : {}) },
    body,
  };
}

export function openGpt(asset: Asset): void {
  if (asset.kind !== "network" || asset.body.format !== "gpt") return;
  useWizard.getState().setMethod("language");
  gptClient.restore(asset.body);
}
