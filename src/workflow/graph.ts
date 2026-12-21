import type { ComponentModule, PortDef, PropValue } from "./sdk";

/*
 * A workflow: components (nodes) wired output → input. Wires only join ports of the same type,
 * each input takes one wire, and the wires never loop back — except into a loop input, which is
 * how a world reads the moves of the network it feeds.
 */

export interface NodeDoc {
  id: string;
  /** A built-in component's id, or `custom:<id>` for one written in the workflow. */
  type: string;
  /** Your name for this copy of the component, shown on its card instead of the component's. */
  name?: string;
  props: Record<string, PropValue>;
  x: number;
  y: number;
}

export interface PortRef {
  node: string;
  port: string;
}

export interface Wire {
  id: string;
  from: PortRef;
  to: PortRef;
}

export interface CustomComponent {
  id: string;
  code: string;
}

export interface Workflow {
  nodes: NodeDoc[];
  wires: Wire[];
  /** Components written for this workflow, by id. */
  custom: CustomComponent[];
}

/** Ports and settings: what the canvas needs to know about a component without running it. */
export type ComponentShape = Pick<ComponentModule, "label" | "category" | "summary" | "inputs" | "outputs" | "props">;

export type Lookup = (type: string) => ComponentShape | undefined;

export const inputOf = (c: ComponentShape, port: string): PortDef | undefined => c.inputs.find((p) => p.name === port);
export const outputOf = (c: ComponentShape, port: string): PortDef | undefined => c.outputs.find((p) => p.name === port);

/** Why a wire can't go from `from` to `to`, or null if it can. */
export function wireProblem(flow: Workflow, lookup: Lookup, from: PortRef, to: PortRef): string | null {
  if (from.node === to.node) return "A component can't feed itself.";
  const a = flow.nodes.find((n) => n.id === from.node);
  const b = flow.nodes.find((n) => n.id === to.node);
  const out = a && lookup(a.type) && outputOf(lookup(a.type)!, from.port);
  const inp = b && lookup(b.type) && inputOf(lookup(b.type)!, to.port);
  if (!out || !inp) return "That port is gone.";
  if (out.type !== inp.type) return `${out.label ?? out.name} can't go into ${inp.label ?? inp.name}.`;
  if (!inp.loop && reaches(flow, lookup, to.node, from.node)) return "That would make a loop.";
  return null;
}

/** Whether data flows from node `a` to node `b` (loop inputs don't count). */
function reaches(flow: Workflow, lookup: Lookup, a: string, b: string): boolean {
  const seen = new Set<string>();
  const stack = [a];
  while (stack.length) {
    const n = stack.pop()!;
    if (n === b) return true;
    if (seen.has(n)) continue;
    seen.add(n);
    for (const w of flow.wires) if (w.from.node === n && !isLoop(flow, lookup, w)) stack.push(w.to.node);
  }
  return false;
}

export function isLoop(flow: Workflow, lookup: Lookup, w: Wire): boolean {
  const n = flow.nodes.find((x) => x.id === w.to.node);
  const c = n && lookup(n.type);
  return !!(c && inputOf(c, w.to.port)?.loop);
}

/** Connects two ports, replacing whatever fed the input before. */
export function connect(flow: Workflow, from: PortRef, to: PortRef, id: string): Workflow {
  return { ...flow, wires: [...flow.wires.filter((w) => !(w.to.node === to.node && w.to.port === to.port)), { id, from, to }] };
}

export function removeNode(flow: Workflow, id: string): Workflow {
  return { ...flow, nodes: flow.nodes.filter((n) => n.id !== id), wires: flow.wires.filter((w) => w.from.node !== id && w.to.node !== id) };
}

/** Nodes in an order where everything a node reads (except loop inputs) comes first. */
export function order(flow: Workflow, lookup: Lookup): NodeDoc[] {
  const wires = flow.wires.filter((w) => !isLoop(flow, lookup, w));
  const indeg = new Map(flow.nodes.map((n) => [n.id, 0]));
  for (const w of wires) indeg.set(w.to.node, (indeg.get(w.to.node) ?? 0) + 1);
  const ready = flow.nodes.filter((n) => !indeg.get(n.id));
  const out: NodeDoc[] = [];
  while (ready.length) {
    const n = ready.shift()!;
    out.push(n);
    for (const w of wires)
      if (w.from.node === n.id) {
        const left = indeg.get(w.to.node)! - 1;
        indeg.set(w.to.node, left);
        if (!left) ready.push(flow.nodes.find((x) => x.id === w.to.node)!);
      }
  }
  return out;
}

/** The wire into an input, if any. */
export const wireInto = (flow: Workflow, node: string, port: string) => flow.wires.find((w) => w.to.node === node && w.to.port === port);
