/**
 * A minimal reverse-mode autograd tensor.
 *
 * Storage is always a contiguous Float32Array in row-major order. Operations live in
 * `ops.ts` as pure functions; each one records its parents and a backward closure so
 * `loss.backward()` can propagate gradients through arbitrary graphs (MLPs, attention, ...).
 */
export type Shape = number[];

let gradEnabled = true;

/** Run `fn` without recording a graph — use for inference and visualization passes. */
export function noGrad<T>(fn: () => T): T {
  const previous = gradEnabled;
  gradEnabled = false;
  try {
    return fn();
  } finally {
    gradEnabled = previous;
  }
}

export function isGradEnabled(): boolean {
  return gradEnabled;
}

export function sizeOf(shape: readonly number[]): number {
  let size = 1;
  for (const dim of shape) size *= dim;
  return size;
}

let nextId = 0;

export class Tensor {
  readonly id = nextId++;
  data: Float32Array;
  readonly shape: Shape;
  readonly size: number;
  grad: Float32Array | null = null;
  requiresGrad: boolean;
  /** Parents in the autograd graph (empty for leaves). */
  parents: Tensor[] = [];
  backwardFn: (() => void) | null = null;
  name?: string;

  constructor(data: Float32Array | number[], shape: Shape, requiresGrad = false) {
    this.data = data instanceof Float32Array ? data : Float32Array.from(data);
    this.shape = [...shape];
    this.size = sizeOf(shape);
    if (this.data.length !== this.size) {
      throw new Error(`Tensor data length ${this.data.length} does not match shape [${shape.join(", ")}].`);
    }
    this.requiresGrad = requiresGrad;
  }

  static zeros(shape: Shape, requiresGrad = false): Tensor {
    return new Tensor(new Float32Array(sizeOf(shape)), shape, requiresGrad);
  }

  static ones(shape: Shape, requiresGrad = false): Tensor {
    return new Tensor(new Float32Array(sizeOf(shape)).fill(1), shape, requiresGrad);
  }

  static scalar(value: number, requiresGrad = false): Tensor {
    return new Tensor(new Float32Array([value]), [], requiresGrad);
  }

  static from2D(rows: readonly (readonly number[])[]): Tensor {
    const r = rows.length;
    const c = r ? rows[0].length : 0;
    const data = new Float32Array(r * c);
    rows.forEach((row, i) => data.set(row, i * c));
    return new Tensor(data, [r, c]);
  }

  get ndim(): number {
    return this.shape.length;
  }

  item(): number {
    return this.data[0];
  }

  ensureGrad(): Float32Array {
    if (!this.grad) this.grad = new Float32Array(this.size);
    return this.grad;
  }

  zeroGrad(): void {
    this.grad?.fill(0);
  }

  detach(): Tensor {
    return new Tensor(this.data, this.shape, false);
  }

  clone(): Tensor {
    return new Tensor(this.data.slice(), this.shape, this.requiresGrad);
  }

  /** Back-propagate from this tensor. Non-scalar roots are seeded with ones. */
  backward(seed?: Float32Array): void {
    const order: Tensor[] = [];
    const visited = new Set<number>();
    const stack: [Tensor, boolean][] = [[this, false]];
    while (stack.length) {
      const [node, processed] = stack.pop()!;
      if (processed) {
        order.push(node);
        continue;
      }
      if (visited.has(node.id)) continue;
      visited.add(node.id);
      stack.push([node, true]);
      for (const parent of node.parents) if (!visited.has(parent.id) && parent.requiresGrad) stack.push([parent, false]);
    }
    const grad = this.ensureGrad();
    if (seed) grad.set(seed);
    else grad.fill(1);
    for (let i = order.length - 1; i >= 0; i -= 1) order[i].backwardFn?.();
    // Free intermediate graph references so memory can be reclaimed.
    for (const node of order) {
      if (node.parents.length) {
        node.parents = [];
        node.backwardFn = null;
      }
    }
  }
}

/**
 * Create an op result. When gradients are disabled or no parent needs them, the graph
 * edge is skipped entirely so inference stays allocation-light.
 */
export function makeResult(
  data: Float32Array,
  shape: Shape,
  parents: Tensor[],
  backward: (out: Tensor) => void,
): Tensor {
  const needsGrad = gradEnabled && parents.some((p) => p.requiresGrad);
  const out = new Tensor(data, shape, needsGrad);
  if (needsGrad) {
    out.parents = parents;
    out.backwardFn = () => {
      if (out.grad) backward(out);
    };
  }
  return out;
}
