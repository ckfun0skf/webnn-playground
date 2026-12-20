import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import "../../core/optim";
import "../../core/nn";
import { hasErrors, prepare, validate, type DataTable } from "../../data/table";
import { recommendHidden, TabularTrainer, type HiddenLayer } from "./trainer";

export const STEPS = ["goal", "examples", "network", "train", "use"] as const;
export type StepId = (typeof STEPS)[number];

export interface TrainingOptions {
  epochs: number;
  learningRate: number;
  optimizer: string;
  batchSize: number;
  holdout: number;
}

export const DEFAULT_TRAINING: TrainingOptions = { epochs: 200, learningRate: 0.01, optimizer: "adam", batchSize: 16, holdout: 0.2 };

interface BuilderState {
  step: StepId;
  /** Name of the example set, used for file names. */
  name: string;
  table: DataTable | null;
  /** Custom hidden layers; null follows the recommendation for the data. */
  hidden: HiddenLayer[] | null;
  training: TrainingOptions;
  seed: number;

  /* Runtime only (not saved). */
  trainer: TabularTrainer | null;
  running: boolean;
  /** Bumped after training progress so views re-read the trainer. */
  tick: number;

  setStep(step: StepId): void;
  loadTable(name: string, table: DataTable): void;
  updateTable(fn: (t: DataTable) => DataTable): void;
  setHidden(hidden: HiddenLayer[] | null): void;
  setTraining(patch: Partial<TrainingOptions>): void;
  /** New random starting weights. */
  restart(): void;
  ensureTrainer(): TabularTrainer | null;
  setRunning(running: boolean): void;
  bump(): void;
}

/** Storage that never throws: a table too large for localStorage is simply not saved. */
const safeStorage = createJSONStorage(() => ({
  getItem: (k: string) => localStorage.getItem(k),
  setItem: (k: string, v: string) => {
    try {
      localStorage.setItem(k, v);
    } catch {
      localStorage.removeItem(k);
    }
  },
  removeItem: (k: string) => localStorage.removeItem(k),
}));

export const useBuilder = create<BuilderState>()(
  persist(
    (set, get) => ({
      step: "goal",
      name: "",
      table: null,
      hidden: null,
      training: DEFAULT_TRAINING,
      seed: 1,
      trainer: null,
      running: false,
      tick: 0,

      setStep: (step) => set({ step }),
      loadTable: (name, table) => set({ name, table, hidden: null, trainer: null, running: false, step: "examples" }),
      updateTable: (fn) => {
        const t = get().table;
        if (t) set({ table: fn(t), trainer: null, running: false });
      },
      setHidden: (hidden) => set({ hidden, trainer: null, running: false }),
      setTraining: (patch) => {
        const training = { ...get().training, ...patch };
        const trainer = get().trainer;
        // Learning rate can change mid-training; anything else starts a fresh run.
        const restartNeeded = ["optimizer", "batchSize", "holdout"].some((k) => k in patch && patch[k as keyof TrainingOptions] !== get().training[k as keyof TrainingOptions]);
        if (trainer && patch.learningRate !== undefined) trainer.setLearningRate(patch.learningRate);
        set({ training, ...(restartNeeded ? { trainer: null, running: false } : {}) });
      },
      restart: () => set((s) => ({ seed: s.seed + 1, trainer: null, running: false })),
      ensureTrainer: () => {
        const s = get();
        if (s.trainer) return s.trainer;
        if (!s.table || hasErrors(validate(s.table))) return null;
        const data = prepare(s.table);
        if (!data.n) return null;
        const { learningRate, optimizer, batchSize, holdout } = s.training;
        const trainer = new TabularTrainer(data, { hidden: s.hidden ?? recommendHidden(data, data.n), optimizer, learningRate, batchSize, holdout, seed: s.seed });
        trainer.record();
        set({ trainer });
        return trainer;
      },
      setRunning: (running) => set({ running }),
      bump: () => set((s) => ({ tick: s.tick + 1 })),
    }),
    {
      name: "webnn-playground/model-builder",
      version: 1,
      storage: safeStorage,
      // Older saves may use activations that only the training engine runs; keep networks portable.
      merge: (persisted, current) => {
        const p = (persisted ?? {}) as Partial<BuilderState>;
        const hidden = p.hidden?.map((h) => (["relu", "tanh", "sigmoid"].includes(h.activation) ? h : { ...h, activation: "relu" })) ?? null;
        return { ...current, ...p, hidden };
      },
      partialize: (s) => ({ step: s.step === "train" || s.step === "use" ? "network" : s.step, name: s.name, table: s.table, hidden: s.hidden, training: s.training, seed: s.seed }),
    },
  ),
);

/** Which steps can be opened, given the current data and model. */
export function reachable(s: Pick<BuilderState, "table" | "trainer">): Record<StepId, boolean> {
  const valid = !!s.table && !hasErrors(validate(s.table));
  return { goal: true, examples: !!s.table, network: valid, train: valid, use: valid && !!s.trainer && s.trainer.epoch > 0 };
}
