# WebNN Playground

An interactive lab for learning and researching neural networks, running entirely in the browser. It ships as a static site on GitHub Pages: training, inference and simulations all happen client-side, on the main thread or in Web Workers.

## Tools

| Page | What you can do |
| --- | --- |
| **Learn** | Subjects and lessons, step by step, all on one page. Hands-on lessons let you do the work yourself: drag a neuron's weights until the line fits, follow the gradient arrows, build a network a neuron at a time, or nudge every weight of a small network to see which one moves the error most and walk the error backward (backpropagation). Guided lessons open a real tool inside the lesson with a coach that points at what to do. |
| **Lab** | Build an AI as a workflow of components and train it. Examples → a neural network → learn the answers; text → tokenizer → embedding → transformer → predict the next token (a tiny GPT); a game world ↔ a neural network, trained by neuroevolution; a game you only see as a screen → a screen encoder → a network; or a window you share, live: the network sees its pixels and presses keys, and a referee component says when each game starts and ends and scores it, so it learns by neuroevolution as it plays. Wire any outputs to inputs that fit, train by gradient descent or neuroevolution (whichever the workflow supports), then ask it, let it write, or replay its best game. Every component is code you can read; edit a copy or write your own, including how it mutates in neuroevolution. Save a trained workflow to the Library and open it again later. |
| **Library** | Everything you save — example tables, text, code, untrained designs and trained networks (supervised, evolved or language models) — in one place. Each card offers what the other tools can do with it: start a Lab workflow from a table, a text or a game, train a network on a table, evolve a trained network further, run code that makes examples. Import and export as JSON, or ONNX for dense networks. |

Lessons also open the single-purpose tools: the **Model Builder** (a step-by-step wizard for a table or a tiny GPT), the **Neural Lab** (a live 2-D MLP where every neuron shows its decision map), the **Optimizer Arena** (SGD, Momentum, Adam, Lion… racing down 3-D loss landscapes), the **Transformer Lab** (train a GPT and inspect every attention head) and **Neuroevolution** (evolve agents for a JavaScript environment you can edit).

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
  workflow/    the Lab's component SDK, built-in components, graph rules and runtime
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
