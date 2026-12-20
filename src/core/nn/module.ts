import { Tensor } from "../tensor";

/**
 * Base class for every trainable component. Parameters and child modules are registered
 * by name so that state can be enumerated, visualized, serialized and optimized generically.
 */
export abstract class Module {
  training = true;
  private readonly ownParams = new Map<string, Tensor>();
  private readonly children = new Map<string, Module>();

  abstract forward(x: Tensor): Tensor;

  /** Short human label used by visualizations. */
  describe(): string {
    return this.constructor.name;
  }

  protected param(name: string, tensor: Tensor): Tensor {
    tensor.requiresGrad = true;
    tensor.name = name;
    this.ownParams.set(name, tensor);
    return tensor;
  }

  protected child<M extends Module>(name: string, module: M): M {
    this.children.set(name, module);
    return module;
  }

  namedParameters(prefix = ""): [string, Tensor][] {
    const out: [string, Tensor][] = [];
    for (const [name, t] of this.ownParams) out.push([prefix + name, t]);
    for (const [name, m] of this.children) out.push(...m.namedParameters(`${prefix}${name}.`));
    return out;
  }

  parameters(): Tensor[] {
    return this.namedParameters().map(([, t]) => t);
  }

  modules(): Module[] {
    return [this, ...[...this.children.values()].flatMap((m) => m.modules())];
  }

  train(on = true): this {
    for (const m of this.modules()) m.training = on;
    return this;
  }

  eval(): this {
    return this.train(false);
  }

  zeroGrad(): void {
    for (const p of this.parameters()) p.zeroGrad();
  }

  parameterCount(): number {
    return this.parameters().reduce((n, p) => n + p.size, 0);
  }

  stateDict(): Record<string, { shape: number[]; data: number[] }> {
    return Object.fromEntries(
      this.namedParameters().map(([name, t]) => [name, { shape: [...t.shape], data: Array.from(t.data) }]),
    );
  }

  loadStateDict(state: Record<string, { shape: number[]; data: number[] }>): void {
    for (const [name, t] of this.namedParameters()) {
      const entry = state[name];
      if (!entry) throw new Error(`Missing parameter "${name}" in state.`);
      if (entry.data.length !== t.size) throw new Error(`Shape mismatch for "${name}".`);
      t.data.set(entry.data);
    }
  }
}
