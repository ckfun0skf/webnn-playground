/**
 * Generic plugin registry. Every extensible concept (activations, layers, optimizers,
 * losses, datasets, experiments, ...) is a registry of plain descriptor objects, so new
 * capabilities are added by registering a descriptor — no switch statements to edit.
 */
export interface Descriptor {
  id: string;
  label: string;
}

export class Registry<T extends Descriptor> {
  private readonly items = new Map<string, T>();

  constructor(readonly kind: string) {}

  register(item: T): T {
    // Hot module reloading re-runs registration modules; replace instead of failing in dev.
    if (this.items.has(item.id) && !import.meta.env?.DEV) throw new Error(`${this.kind} "${item.id}" is already registered.`);
    this.items.set(item.id, item);
    return item;
  }

  get(id: string): T {
    const item = this.items.get(id);
    if (!item) throw new Error(`Unknown ${this.kind} "${id}".`);
    return item;
  }

  has(id: string): boolean {
    return this.items.has(id);
  }

  list(filter?: (item: T) => boolean): T[] {
    const all = [...this.items.values()];
    return filter ? all.filter(filter) : all;
  }
}

/** Declarative hyper-parameter schema, used to auto-generate controls in the UI. */
export type HyperParam =
  | {
      kind: "number";
      label: string;
      default: number;
      min: number;
      max: number;
      step?: number;
      /** Render the slider on a log scale (learning rates, epsilons, ...). */
      log?: boolean;
      hint?: string;
    }
  | { kind: "boolean"; label: string; default: boolean; hint?: string };

export type HyperSchema = Record<string, HyperParam>;

export function defaultsOf(schema: HyperSchema): Record<string, number | boolean> {
  return Object.fromEntries(Object.entries(schema).map(([key, p]) => [key, p.default]));
}
