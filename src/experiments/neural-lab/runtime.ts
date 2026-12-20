import { useEffect, useRef, useSyncExternalStore } from "react";
import type { GridTrace, LabSession } from "./engine";

export const GRID_RES = 64;

/**
 * Mutable runtime shared by the lab's views. Canvases subscribe to every frame and draw
 * imperatively; React views subscribe to a throttled tick to keep re-renders cheap.
 */
export const runtime = {
  session: null as LabSession | null,
  grid: null as GridTrace | null,
  tick: 0,
  lastTick: 0,
  frameListeners: new Set<() => void>(),
  tickListeners: new Set<() => void>(),

  /** Recompute the grid trace and notify everyone (used when paused). */
  refresh(): void {
    if (!this.session) return;
    this.grid = this.session.grid(GRID_RES);
    this.emitFrame(true);
  },

  emitFrame(forceTick = false): void {
    this.frameListeners.forEach((l) => l());
    const now = performance.now();
    if (forceTick || now - this.lastTick > 110) {
      this.lastTick = now;
      this.tick += 1;
      this.tickListeners.forEach((l) => l());
    }
  },
};

/** Re-render the calling component at the throttled UI tick rate. */
export function useTick(): number {
  return useSyncExternalStore(
    (l) => {
      runtime.tickListeners.add(l);
      return () => runtime.tickListeners.delete(l);
    },
    () => runtime.tick,
  );
}

/** Run `draw` on every animation frame that produced new data. */
export function useFrame(draw: () => void, deps: unknown[] = []): void {
  const latest = useRef(draw);
  latest.current = draw;
  useEffect(() => {
    const l = () => latest.current();
    runtime.frameListeners.add(l);
    l();
    return () => {
      runtime.frameListeners.delete(l);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}

if (import.meta.env.DEV) (globalThis as unknown as { __lab: typeof runtime }).__lab = runtime;
