import type { ComponentType, ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { Registry, type Descriptor } from "../../core/registry";

/**
 * Ways to teach a network. Each method is a plug-in: it brings its own data sources and its
 * own wizard steps (after the shared Goal step), or points to the experiment where it lives.
 * Add a method by registering it in `model-builder/index.ts`.
 */

export interface FlowStep {
  id: string;
  label: string;
  icon: LucideIcon;
  title: string;
  guide: ReactNode;
  /** Label of the button that leads to this step's successor. */
  next?: string;
  render: () => ReactNode;
}

/** A method's live wizard state. */
export interface Flow {
  steps: FlowStep[];
  /** Current step id; "goal" is the shared first step. */
  step: string;
  setStep(id: string): void;
  open: Record<string, boolean>;
  /** Why the next step is locked, in plain words. */
  blocker: string | null;
}

export interface BuilderMethod extends Descriptor {
  /** Name of the methodology, e.g. "Supervised learning". */
  method: string;
  icon: LucideIcon;
  body: string;
  uses: string;
  /** Methods that live in another experiment open it instead of a wizard. */
  route?: string;
  /** Hook that runs the wizard for this method. */
  useFlow?: () => Flow;
  /** Where the data comes from, shown under the method cards on the Goal step. */
  sources?: { title: string; Component: ComponentType };
}

export const builderMethods = new Registry<BuilderMethod>("builder method");

export const useWizard = create<{ method: string; setMethod(id: string): void }>()(
  persist((set) => ({ method: "supervised", setMethod: (method) => set({ method }) }), { name: "webnn-playground/builder-method" }),
);
