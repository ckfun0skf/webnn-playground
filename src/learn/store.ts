import { create } from "zustand";
import { persist } from "zustand/middleware";

interface LearnState {
  /** The open lesson and step, or null. */
  active: { id: string; step: number } | null;
  minimized: boolean;
  completed: string[];
  start(id: string): void;
  go(step: number): void;
  finish(): void;
  exit(): void;
  setMinimized(minimized: boolean): void;
}

export const useLearn = create<LearnState>()(
  persist(
    (set, get) => ({
      active: null,
      minimized: false,
      completed: [],
      start: (id) => set({ active: { id, step: 0 }, minimized: false }),
      go: (step) => {
        const a = get().active;
        if (a) set({ active: { ...a, step } });
      },
      finish: () => {
        const a = get().active;
        if (a) set((s) => ({ active: null, completed: s.completed.includes(a.id) ? s.completed : [...s.completed, a.id] }));
      },
      exit: () => set({ active: null }),
      setMinimized: (minimized) => set({ minimized }),
    }),
    { name: "webnn-playground/learn", version: 1 },
  ),
);
