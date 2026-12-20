import { useEffect, useRef } from "react";
import { create } from "zustand";
import type { LucideIcon } from "lucide-react";

/**
 * Global command bus. The shell contributes navigation commands; each mounted experiment
 * contributes its own (play, step, reset, ...) through `useCommands`. Commands appear in
 * the palette and their `keys` become keyboard shortcuts.
 */
export interface Command {
  id: string;
  label: string;
  group: string;
  icon?: LucideIcon;
  /** Shortcut, e.g. "space", "r", "shift+s", "mod+k". */
  keys?: string;
  run: () => void;
  /** Hidden from the palette and shortcuts when false. */
  enabled?: boolean;
}

interface CommandState {
  sources: Record<string, Command[]>;
  paletteOpen: boolean;
  setSource(source: string, commands: Command[]): void;
  removeSource(source: string): void;
  setPaletteOpen(open: boolean): void;
}

export const useCommandStore = create<CommandState>((set) => ({
  sources: {},
  paletteOpen: false,
  setSource: (source, commands) => set((s) => ({ sources: { ...s.sources, [source]: commands } })),
  removeSource: (source) =>
    set((s) => {
      const next = { ...s.sources };
      delete next[source];
      return { sources: next };
    }),
  setPaletteOpen: (paletteOpen) => set({ paletteOpen }),
}));

export function allCommands(sources: Record<string, Command[]>): Command[] {
  return Object.values(sources)
    .flat()
    .filter((c) => c.enabled !== false);
}

/** Register commands while the calling component is mounted. Latest closures are always used. */
export function useCommands(source: string, commands: Command[]): void {
  const latest = useRef(commands);
  latest.current = commands;
  const signature = commands.map((c) => `${c.id}:${c.label}:${c.enabled !== false}:${c.keys ?? ""}`).join("|");
  useEffect(() => {
    const wrapped = latest.current.map((c) => ({
      ...c,
      run: () => latest.current.find((x) => x.id === c.id)?.run(),
    }));
    useCommandStore.getState().setSource(source, wrapped);
  }, [source, signature]);
  useEffect(() => () => useCommandStore.getState().removeSource(source), [source]);
}

export function matchesKeys(event: KeyboardEvent, keys: string): boolean {
  const parts = keys.toLowerCase().split("+");
  const key = parts[parts.length - 1];
  const mod = parts.includes("mod");
  const shift = parts.includes("shift");
  const eventKey = event.key === " " ? "space" : event.key.toLowerCase();
  if (mod !== (event.metaKey || event.ctrlKey)) return false;
  if (shift !== event.shiftKey) return false;
  if (event.altKey) return false;
  return eventKey === key || (key === "right" && eventKey === "arrowright") || (key === "left" && eventKey === "arrowleft");
}

export function formatKeys(keys: string): string[] {
  const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform);
  return keys.split("+").map((k) => {
    switch (k) {
      case "mod":
        return isMac ? "⌘" : "Ctrl";
      case "shift":
        return "⇧";
      case "space":
        return "Space";
      case "right":
        return "→";
      case "left":
        return "←";
      default:
        return k.toUpperCase();
    }
  });
}
