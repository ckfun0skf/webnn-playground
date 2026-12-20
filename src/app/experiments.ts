import type { ComponentType, LazyExoticComponent } from "react";
import type { LucideIcon } from "lucide-react";
import { Registry, type Descriptor } from "../core/registry";

/**
 * An experiment is a self-contained plugin: a lazily-loaded page plus metadata for the
 * shell (navigation, home gallery, command palette). Register one in `experiments/index.ts`.
 */
export interface ExperimentDescriptor extends Descriptor {
  /** Label for the phone navigation bar (a word or two). */
  shortLabel: string;
  /** One-line pitch shown on the home gallery. */
  tagline: string;
  icon: LucideIcon;
  /** Accent color for nav highlight and card glow. */
  accent: string;
  tags: string[];
  component: LazyExoticComponent<ComponentType>;
  /** Animated preview drawn on the home card. */
  preview?: ComponentType;
}

export const experiments = new Registry<ExperimentDescriptor>("experiment");
