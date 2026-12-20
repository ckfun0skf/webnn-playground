# WebNN Playground

An interactive lab for learning and researching neural networks, running entirely in the browser. It ships as a static site on GitHub Pages: training, inference and simulations all happen client-side, on the main thread or in Web Workers.

## Tools

| Tool | What you can do |
| --- | --- |
| **Model Builder** | A step-by-step wizard for people new to AI. Pick how the network should learn. **Learn from examples** (supervised): a spreadsheet-like table you can type into, paste into, import or export as CSV (choosing which columns are inputs and which is the answer), or fill from code. Then design the network, train it with plain-language feedback, and use it on new cases or a whole CSV. **Learn to write** (a tiny GPT): pick or import text, or generate it with code; build a character, subword (BPE) or word tokenizer and see how it splits text; size the embedding and layers with presets timed on your own device; train; then let it write token by token, with an inspector that follows each token through every attention head, neuron and probability. |
| **Library** | Everything you save — example tables, text, code, untrained designs and trained networks (supervised, evolved or language models) — in one place. Each card offers what the other tools can do with it: train a network on a table, turn a table into text for a language model, evolve a trained network further, run code that makes examples. Import and export as JSON, or ONNX for dense networks. |
| **Neural Lab** | Build an MLP on 2-D datasets and train it live. Every neuron shows its own decision map, and edges show weights and gradients as you hover. Click a neuron to ablate it. Paint your own data. Inspect loss, gradient norms, update ratios, weight histograms over time, dead or saturated units, and compare archived runs. Configurations are shareable by URL. |
| **Optimizer Arena** | Race SGD, Momentum, Nesterov, Adagrad, RMSProp, Adam, AdamW and Lion across classic loss landscapes (Rosenbrock, Himmelblau, Rastrigin, Ackley, …) in synchronized 3-D and contour views. Click to move the start point, tune each optimizer, and add gradient noise. |
| **Transformer Lab** | Train a small GPT (causal self-attention, pre-LN blocks, AdamW, warmup-cosine) in a Web Worker, on built-in corpora or your own text. Watch live samples and the train/val curves, and explore every attention head, next-token probabilities and the embedding space. |
| **Neuroevolution** | Evolve agents for a JavaScript environment you can edit (Snake ships built-in). Watch the whole population play live, follow the fitness curves, replay the champion, and export it as JSON or ONNX. Optional WebNN inference where the browser supports it. |

**Learn AI step by step**: the home page has guided lessons grouped by method (supervised learning, gradient descent, neuroevolution, language models). A coach card walks through a real tool, highlights what to click, and checks off each task as you do it.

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
  library/     the hub: saved assets (IndexedDB), the actions tools offer on them, format conversions
  learn/       guided lessons: tracks, lesson registry, the coach overlay
  experiments/ one folder per tool plugin
  playground/  sandboxed environment runtime (Web Worker) for user-authored simulations
  training/    neuroevolution engine and the GPT trainer worker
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

**Everything connects through the library.** A tool saves what it makes as an asset (network, example table, text or code) and registers actions for the assets it can use. No tool imports another. So a network trained on examples written by code can seed neuroevolution, an example table can become text for a language model ("next token is the answer"), and an environment module, which reports its own fitness, is all neuroevolution needs.

The tensor library is a general reverse-mode autograd engine (broadcasting, batched matmul, softmax, layer norm, embeddings, causal masking), so models beyond MLPs, up to the GPT in the Transformer Lab, are built from the same pieces. See [Architecture](docs/ARCHITECTURE.md) for the layers, the extension recipes and the rules each experiment follows.

## Documentation

- [Architecture and extension guide](docs/ARCHITECTURE.md)
- [Playground environment API](docs/PLAYGROUND_API.md) — writing environments for neuroevolution
- [Network formats](docs/NETWORK_FORMATS.md) — native JSON and ONNX
- [Roadmap](docs/ROADMAP.md)
- [Product requirements](docs/PRD.md)
