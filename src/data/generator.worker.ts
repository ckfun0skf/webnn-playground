/// <reference lib="webworker" />
import { createSeededRandom } from "../playground/runtime/random";
import { normalizeGenerated, type GeneratorRequest, type GeneratorResponse } from "./generator";

/* Runs a generator module away from the page, so a slow or endless loop can be stopped. */

const post = (m: GeneratorResponse) => (self as unknown as Worker).postMessage(m);

self.onmessage = async (event: MessageEvent<GeneratorRequest>) => {
  const { source, count, seed } = event.data;
  const url = URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
  try {
    const mod = await import(/* @vite-ignore */ url);
    if (typeof mod.generate !== "function") throw new Error("The code must export a generate() function.");
    const raw = await mod.generate({ random: createSeededRandom(seed), count, seed });
    post({ ok: true, result: normalizeGenerated(raw, Array.isArray(mod.outputs) ? mod.outputs.map(String) : undefined) });
  } catch (error) {
    post({ ok: false, error: error instanceof Error ? error.message : String(error) });
  } finally {
    URL.revokeObjectURL(url);
  }
};
