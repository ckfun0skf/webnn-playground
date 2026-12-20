import { create } from "zustand";

/** Observable summary of the current evolution run (read by guided lessons). */
export const useEvoProgress = create<{ generation: number; best: number; replays: number; template: string }>(() => ({ generation: 0, best: -Infinity, replays: 0, template: "" }));
