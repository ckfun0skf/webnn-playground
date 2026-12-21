import { samples } from "../data/samples";
import type { DataTable } from "../data/table";
import { corpora } from "../data/text";
import { tableToText } from "../data/generator";
import { PLAYGROUND_TEMPLATES } from "../playground/templates";
import type { Asset, AssetMeta } from "../library/types";
import type { Workflow } from "./graph";
import type { Sources } from "./runtime";
import { defaultProps, type ComponentModule, type SourceKind } from "./sdk";

/*
 * Where `source` props get their data: the built-in tables, texts and worlds, and the Library.
 * A choice is stored as an id ("sample:exam", "corpus:rhymes", "template:snake", "library:<id>").
 */

export interface SourceOption {
  value: string;
  label: string;
  hint?: string;
}

export interface WorldData {
  source: string;
  name: string;
  inputSize: number;
  outputSize: number;
  screen?: { width: number; height: number };
  config: Record<string, unknown>;
}

const LIBRARY_KIND: Record<SourceKind, Asset["kind"]> = { table: "dataset", text: "text", world: "code" };

export function sourceOptions(kind: SourceKind, library: AssetMeta[]): SourceOption[] {
  const builtIn: SourceOption[] =
    kind === "table"
      ? samples.map((s) => ({ value: `sample:${s.id}`, label: s.label, hint: s.question }))
      : kind === "text"
        ? corpora.list().map((c) => ({ value: `corpus:${c.id}`, label: c.label, hint: c.hint }))
        : PLAYGROUND_TEMPLATES.filter((t) => t.id !== "blank").map((t) => ({ value: `template:${t.id}`, label: t.name, hint: `${t.inputSize} inputs → ${t.outputSize} moves` }));
  // A text can also be a table of examples, written one example per line.
  const mine = library
    .filter((a) => a.kind === LIBRARY_KIND[kind] || (kind === "text" && a.kind === "dataset"))
    .filter((a) => kind !== "world" || a.role === "environment")
    .map((a) => ({ value: `library:${a.id}`, label: a.name, hint: `Library · ${a.summary}` }));
  return [...builtIn, ...mine];
}

export async function resolveSource(kind: SourceKind, value: string, loadAsset: (id: string) => Promise<Asset | null | undefined>): Promise<unknown> {
  const [where, id] = [value.slice(0, value.indexOf(":")), value.slice(value.indexOf(":") + 1)];
  if (where === "library") {
    const a = await loadAsset(id);
    if (!a) return undefined;
    if (a.kind === "dataset") return kind === "text" ? tableToText(a.body.table) : (a.body.table satisfies DataTable);
    if (a.kind === "text") return a.body.text;
    if (a.kind === "code" && a.body.role === "environment") {
      const t = PLAYGROUND_TEMPLATES.find((x) => x.id === a.body.template);
      return { source: a.body.source, name: a.name, inputSize: a.inputs ?? t?.inputSize ?? 0, outputSize: a.outputs ?? t?.outputSize ?? 0, screen: t?.screen, config: {} } satisfies WorldData;
    }
    return undefined;
  }
  if (kind === "table") return samples.find((s) => s.id === id)?.build();
  if (kind === "text") return corpora.has(id) ? corpora.get(id).generate() : undefined;
  const t = PLAYGROUND_TEMPLATES.find((x) => x.id === id);
  return t ? ({ source: t.source, name: t.name, inputSize: t.inputSize, outputSize: t.outputSize, screen: "screen" in t ? t.screen : undefined, config: {} } satisfies WorldData) : undefined;
}

/** Looks up the data of every `source` prop in the workflow. */
export async function resolveSources(flow: Workflow, modules: Record<string, ComponentModule>, loadAsset: (id: string) => Promise<Asset | null | undefined>): Promise<Sources> {
  const out: Sources = {};
  for (const n of flow.nodes) {
    const m = modules[n.type];
    if (!m) continue;
    const props = { ...defaultProps(m), ...n.props };
    for (const [key, def] of Object.entries(m.props))
      if (def.kind === "source") (out[n.id] ??= {})[key] = await resolveSource(def.source, String(props[key]), loadAsset);
  }
  return out;
}
