import { features } from "../../data/datasets2d";
import type { LabConfig, LabSession } from "./engine";

/** Inputs every 2D pattern can be learned from: the dot's position. */
const POSITION = ["x", "y"];
const RELU_LIKE = ["relu", "leaky-relu", "elu", "gelu", "silu", "softplus"];

/** One reason a run can be stuck, with the settings that remove it. */
export interface Cause {
  id: "lr" | "init" | "l2" | "l1" | "batch" | "inputs" | "luck";
  /** Plain-words explanation. */
  text: string;
  /** Short name of the fix, for the button. */
  fix: string;
  patch: Partial<LabConfig>;
}

export interface Diagnosis {
  /** A hidden layer gives the same output for every dot, so nothing reaches the output. */
  flat: boolean;
  /** Most likely first; "luck" only when no setting explains it. */
  causes: Cause[];
  /** Every fix together, plus new starting weights. */
  patch: Partial<LabConfig>;
}

const label = (id: string) => features.list().find((f) => f.id === id)?.label ?? id;

/** Settings known to keep a network flat whatever its starting weights (measured on the lab's datasets). */
function causesOf(c: LabConfig, safeLr: number): Cause[] {
  const causes: Cause[] = [];
  const lr = Number(c.hyper.lr);
  if (lr > safeLr * 1.5)
    causes.push({
      id: "lr",
      text: `The learning rate (${lr}) is too high — every step overshoots and pushes the neurons to their limits.`,
      fix: `learning rate ${safeLr}`,
      patch: { hyper: { ...c.hyper, lr: safeLr } },
    });
  if (c.init === "zeros") {
    const he = c.hidden.some((h) => RELU_LIKE.includes(h.activation));
    causes.push({
      id: "init",
      text: "Weight init is Zeros: every neuron starts identical, so they all output the same thing.",
      fix: he ? "He init" : "Xavier init",
      patch: { init: he ? "he" : "xavier" },
    });
  }
  if (c.l2 >= 0.005)
    causes.push({ id: "l2", text: `The L2 penalty (${c.l2}) is so strong it pulls every weight to zero.`, fix: "L2 off", patch: { l2: 0 } });
  if (c.l1 >= 0.001)
    causes.push({ id: "l1", text: `The L1 penalty (${c.l1}) is so strong it pulls every weight to zero.`, fix: "L1 off", patch: { l1: 0 } });
  if (c.batchSize <= 2)
    causes.push({
      id: "batch",
      text: `Batch size ${c.batchSize}: every step learns from ${c.batchSize === 1 ? "a single dot" : "two dots"}, so it lurches around.`,
      fix: "batch 16",
      patch: { batchSize: 16 },
    });
  const missing = POSITION.filter((id) => !c.features.includes(id));
  if (missing.length) {
    const names = missing.map(label).join(" and ");
    causes.push({
      id: "inputs",
      text: `${names} ${missing.length > 1 ? "are" : "is"} off — this pattern depends on where the dot sits on both axes.`,
      fix: `turn ${names} on`,
      patch: { features: features.list().map((f) => f.id).filter((id) => c.features.includes(id) || missing.includes(id)) },
    });
  }
  if (!causes.length)
    causes.push({ id: "luck", text: "Starting again from new random weights usually gets it moving.", fix: "new weights", patch: {} });
  return causes;
}

/**
 * Explain why a classification run is stuck, or return null when it is learning (or may still be).
 * Healthy runs can sit just below chance for a while before breaking through, so "guessing" means a
 * loss at or above chance after 30 epochs; a fully flat layer is stuck for good at any time.
 */
export function diagnose(s: LabSession, safeLr: number): Diagnosis | null {
  if (s.task !== "classification" || !s.train.length || s.epoch < 2) return null;
  const recent = s.history.trainLoss.slice(-5);
  const mean = recent.reduce((a, b) => a + b, 0) / Math.max(1, recent.length);
  const guessing = recent.length > 0 && (!Number.isFinite(mean) || (s.epoch >= 30 && mean >= Math.log(s.outputs)));
  const flat = s.activationStats().flat.some((f) => f >= 1);
  if (!guessing && !flat) return null;
  const causes = causesOf(s.config, safeLr);
  const patch: Partial<LabConfig> = { seed: s.config.seed + 1 };
  for (const cause of causes) Object.assign(patch, cause.patch);
  return { flat, causes, patch };
}
