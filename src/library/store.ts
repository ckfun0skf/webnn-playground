import { create } from "zustand";
import { assetDb } from "./db";
import type { Asset, AssetMeta, NewAsset } from "./types";

interface LibraryState {
  items: AssetMeta[];
  loaded: boolean;
  /** Last saved asset, for the "Saved" confirmation. */
  justSaved: AssetMeta | null;
  refresh(): Promise<void>;
  save(asset: NewAsset, replace?: string): Promise<AssetMeta>;
  rename(id: string, name: string): Promise<void>;
  remove(id: string): Promise<void>;
  clearSaved(): void;
}

const newId = () => (typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));

const sortItems = (items: AssetMeta[]) => [...items].sort((a, b) => b.updatedAt - a.updatedAt);

export const useLibrary = create<LibraryState>()((set, get) => ({
  items: [],
  loaded: false,
  justSaved: null,
  refresh: async () => {
    const items = await assetDb.list();
    set({ items: sortItems(items), loaded: true });
  },
  save: async (input, replace) => {
    const now = Date.now();
    const previous = replace ? get().items.find((i) => i.id === replace) : undefined;
    const bytes = JSON.stringify(input.body).length;
    const asset = { ...input, id: previous?.id ?? newId(), createdAt: previous?.createdAt ?? now, updatedAt: now, bytes } as Asset;
    await assetDb.put(asset);
    const { body: _body, ...meta } = asset;
    set((s) => ({ items: sortItems([meta as AssetMeta, ...s.items.filter((i) => i.id !== asset.id)]), justSaved: meta as AssetMeta }));
    return meta as AssetMeta;
  },
  rename: async (id, name) => {
    const meta = get().items.find((i) => i.id === id);
    if (!meta) return;
    const next = { ...meta, name, updatedAt: Date.now() };
    await assetDb.putMeta(next);
    set((s) => ({ items: sortItems(s.items.map((i) => (i.id === id ? next : i))) }));
  },
  remove: async (id) => {
    await assetDb.remove(id);
    set((s) => ({ items: s.items.filter((i) => i.id !== id) }));
  },
  clearSaved: () => set({ justSaved: null }),
}));

export const loadAsset = (id: string) => assetDb.get(id);

/** Unique name among assets of a kind: "Fruit sorter", "Fruit sorter 2", … */
export function uniqueName(name: string, kind: AssetMeta["kind"]): string {
  const taken = new Set(useLibrary.getState().items.filter((i) => i.kind === kind).map((i) => i.name));
  if (!taken.has(name)) return name;
  let n = 2;
  while (taken.has(`${name} ${n}`)) n += 1;
  return `${name} ${n}`;
}
