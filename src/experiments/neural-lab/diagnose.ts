import type { LabSession } from "./engine";

/** Inputs every 2D pattern can be learned from: the dot's position. */
const POSITION = ["x", "y"];

export interface Diagnosis {
  /** Hidden layers whose neurons all give the same output everywhere (nothing passes through). */
  flatLayers: number[];
  /** Loss no better than guessing after a fair amount of training. */
  guessing: boolean;
  /** The learning rate, and whether it is well above the safe one. */
  lr: number;
  lrTooHigh: boolean;
  /** Position inputs (x, y) that are switched off. */
  missing: string[];
}

/**
 * Explain why a classification run is stuck, or return null when it is learning (or may still be).
 * Healthy runs can sit near chance for a while before breaking through, so "guessing" means a loss at
 * or above chance after 30 epochs; a fully flat layer is stuck for good at any time.
 */
export function diagnose(s: LabSession, safeLr: number): Diagnosis | null {
  if (s.task !== "classification" || !s.train.length || s.epoch < 2) return null;
  const recent = s.history.trainLoss.slice(-5);
  const mean = recent.reduce((a, b) => a + b, 0) / Math.max(1, recent.length);
  const guessing = recent.length > 0 && (!Number.isFinite(mean) || (s.epoch >= 30 && mean >= Math.log(s.outputs)));
  const flatLayers = s
    .activationStats()
    .flat.map((f, l) => (f >= 1 ? l : -1))
    .filter((l) => l >= 0);
  if (!guessing && !flatLayers.length) return null;
  const lr = Number(s.config.hyper.lr);
  return {
    flatLayers,
    guessing,
    lr,
    lrTooHigh: lr > safeLr * 1.5,
    missing: POSITION.filter((id) => !s.config.features.includes(id)),
  };
}
