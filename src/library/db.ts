import type { Asset, AssetMeta } from "./types";

/*
 * IndexedDB storage: metadata and bodies live in separate stores so listing the library never
 * reads weights. Falls back to memory when IndexedDB is unavailable (private modes, tests).
 */

const DB = "webnn-playground";
const META = "asset-meta";
const BODY = "asset-body";

let opening: Promise<IDBDatabase | null> | null = null;
const memory = { meta: new Map<string, AssetMeta>(), body: new Map<string, unknown>() };

function open(): Promise<IDBDatabase | null> {
  if (opening) return opening;
  opening = new Promise((resolve) => {
    if (typeof indexedDB === "undefined") return resolve(null);
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(META)) db.createObjectStore(META, { keyPath: "id" });
      if (!db.objectStoreNames.contains(BODY)) db.createObjectStore(BODY);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => resolve(null);
    req.onblocked = () => resolve(null);
  });
  return opening;
}

function done<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function split(asset: Asset): { meta: AssetMeta; body: unknown } {
  const { kind, body, ...rest } = asset;
  return { meta: { ...rest, kind }, body };
}

export const assetDb = {
  async list(): Promise<AssetMeta[]> {
    const db = await open();
    if (!db) return [...memory.meta.values()];
    return done(db.transaction(META).objectStore(META).getAll() as IDBRequest<AssetMeta[]>);
  },

  async get(id: string): Promise<Asset | null> {
    const db = await open();
    if (!db) {
      const meta = memory.meta.get(id);
      return meta ? ({ ...meta, body: memory.body.get(id) } as Asset) : null;
    }
    const tx = db.transaction([META, BODY]);
    const [meta, body] = await Promise.all([done(tx.objectStore(META).get(id) as IDBRequest<AssetMeta | undefined>), done(tx.objectStore(BODY).get(id))]);
    return meta ? ({ ...meta, body } as Asset) : null;
  },

  async put(asset: Asset): Promise<void> {
    const { meta, body } = split(asset);
    const db = await open();
    if (!db) {
      memory.meta.set(meta.id, meta);
      memory.body.set(meta.id, body);
      return;
    }
    const tx = db.transaction([META, BODY], "readwrite");
    tx.objectStore(META).put(meta);
    tx.objectStore(BODY).put(body, meta.id);
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Could not save to the library."));
      tx.onabort = () => reject(tx.error ?? new Error("Saving was cancelled — the browser may be out of storage."));
    });
  },

  async putMeta(meta: AssetMeta): Promise<void> {
    const db = await open();
    if (!db) {
      memory.meta.set(meta.id, meta);
      return;
    }
    await done(db.transaction(META, "readwrite").objectStore(META).put(meta));
  },

  async remove(id: string): Promise<void> {
    const db = await open();
    if (!db) {
      memory.meta.delete(id);
      memory.body.delete(id);
      return;
    }
    const tx = db.transaction([META, BODY], "readwrite");
    tx.objectStore(META).delete(id);
    tx.objectStore(BODY).delete(id);
    await new Promise<void>((resolve) => (tx.oncomplete = () => resolve()));
  },
};
