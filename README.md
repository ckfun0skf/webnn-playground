# WebNN Playground

An interactive lab for learning and researching neural networks, running entirely in the browser. It ships as a static site on GitHub Pages: training, inference and simulations all happen client-side, on the main thread or in Web Workers.

## Experiments

| Experiment | What you can do |
| --- | --- |
| **Neural Lab** | Build an MLP on 2-D datasets and train it live. Every neuron shows its own decision map, and edges show weights and gradients as you hover. Click a neuron to ablate it. Paint your own data. Inspect loss, gradient norms, update ratios, weight histograms over time, dead or saturated units, and compare archived runs. Configurations are shareable by URL. |
| **Optimizer Arena** | Race SGD, Momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW and Lion across classic loss landscapes (Rosenbrock, Himmelblau, Rastrigin, Ackley, …) in synchronized 3-D and contour views. Click to move the start point, tune each optimizer, and add gradient noise. |
| **Transformer Lab** | Train a small GPT (causal self-attention, pre-LN blocks, AdamW, warmup-cosine) in a Web Worker, on built-in corpora or your own text. Watch live samples and the train/val curves, and explore every attention head, next-token probabilities and the embedding space. |
| **Neuroevolution** | Evolve agents for a JavaScript environment you can edit (Snake ships built-in). Watch the whole population play live, follow the fitness curves, replay the champion, and export it as JSON or ONNX. Optional WebNN inference where the browser supports it. |

The command palette (`Ctrl/⌘ K`) lists every action and its keyboard shortcut. On phones and tablets each experiment switches to a touch layout: one full-screen view at a time, view tabs, and a bottom navigation bar (a side rail in landscape).

## Run locally

```bash
npm install
npm run dev        # http://localhost:5173/webnn-playground/
npm test           # unit tests (autograd gradient checks, optimizers, GPT, runtime, genetics)
npm run build      # type-check and build the static site into dist/
```

Pushing to `main` deploys to GitHub Pages through `.github/workflows`.

## Architecture in one minute

```
src/
  core/        framework-free ML library: tensor + autograd, nn modules, optimizers, losses
  data/        dataset, feature, corpus and tokenizer registries
  ui/          design system: theme, controls, charts, canvas helpers
  app/         shell: experiment registry, router, command bus, palette, home gallery
  experiments/ one folder per experiment plugin
  playground/  sandboxed environment runtime (Web Worker) for user-authored simulations
  training/    neuroevolution engine
```

Everything extensible is a **registry of plain descriptors** (`core/registry.ts`). Registering an activation, optimizer, LR schedule, loss, dataset, input feature, loss surface, corpus, tokenizer, layer type or whole experiment makes it appear everywhere it applies. Each one gets UI controls generated from its hyper-parameter schema, so no switch statements need editing. For example:

```ts
import { optimizers } from "./core/optim";

optimizers.register({
  id: "signsgd",
  label: "signSGD",
  color: "#facc15",
  update: "θ ← θ − η·sign(∇)",
  hyper: { lr: { kind: "number", label: "Learning rate", default: 0.01, min: 1e-5, max: 1, log: true } },
  create: (params, h) => { /* return { lr, step, zeroGrad } */ },
});
```

That optimizer immediately shows up in the Neural Lab and as a racer in the Optimizer Arena.

The tensor library is a general reverse-mode autograd engine (broadcasting, batched matmul, softmax, layer norm, embeddings, causal masking), so models beyond MLPs, up to the GPT in the Transformer Lab, are built from the same pieces. See [Architecture](docs/ARCHITECTURE.md) for the layers, the extension recipes and the rules each experiment follows.

## Documentation

- [Architecture and extension guide](docs/ARCHITECTURE.md)
- [Playground environment API](docs/PLAYGROUND_API.md) — writing environments for neuroevolution
- [Network formats](docs/NETWORK_FORMATS.md) — native JSON and ONNX
- [Roadmap](docs/ROADMAP.md)
- [Product requirements](docs/PRD.md)
