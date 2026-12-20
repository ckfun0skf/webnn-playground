# Architecture

WebNN Playground is a static, client-only React application. Nothing runs on a server: training, inference and user-authored simulations execute in the browser's main thread or in Web Workers, and state lives in memory, `localStorage` and the URL.

The design goal is **easy extension**. A neural network is one component among many: the same tensor library powers a 2-D MLP, an optimizer race and a GPT, and every capability is a registered plugin rather than a branch in a switch statement.

## 1. Layers

```
┌──────────────────────────────────────────────────────────────┐
│ app/          shell · router · command bus · home gallery   │
├──────────────────────────────────────────────────────────────┤
│ experiments/  neural-lab · optimizer-arena · transformer-lab │
│               · evolution            (lazy-loaded plugins)   │
├───────────────────────────┬──────────────────────────────────┤
│ ui/  design system        │ data/  datasets · features ·     │
│ controls · charts · canvas│        corpora · tokenizers      │
├───────────────────────────┴──────────────────────────────────┤
│ core/  registry · tensor (autograd) · nn · optim · loss      │
│        model + engine (MLP genome, JS/WebNN inference, ONNX) │
├──────────────────────────────────────────────────────────────┤
│ playground/ sandboxed environment runtime · training/ GA    │
└──────────────────────────────────────────────────────────────┘
```

Rules:

- `core/` and `data/` never import React, the DOM or anything from `ui/`, `app/` or `experiments/`. They run unchanged in Web Workers and in tests.
- `ui/` is presentation only: controls, charts and canvas helpers with no knowledge of experiments.
- An experiment may import anything below it, but never another experiment.

## 2. Registries

`core/registry.ts` defines `Registry<T extends Descriptor>`: a map of plain descriptor objects with `register`, `get`, `has` and `list`. Descriptors carry their own label, formula and hyper-parameter schema, so the UI can render them without special cases.

| Registry | Module | Used by |
| --- | --- | --- |
| `activations` | `core/nn/activations.ts` | Neural Lab layer menus, `Activation` module, glyph previews |
| `initializers` | `core/nn/init.ts` | Neural Lab, `Linear` |
| `layerTypes` | `core/nn/registry.ts` | `buildModel(spec)` |
| `optimizers` | `core/optim/index.ts` | Neural Lab, Optimizer Arena (one racer each), Transformer Lab |
| `schedules` | `core/optim/index.ts` | Transformer Lab |
| `losses` | `core/loss/index.ts` | Neural Lab (filtered by task) |
| `datasets2d`, `features` | `data/datasets2d.ts` | Neural Lab dataset tiles and input nodes |
| `corpora`, `tokenizers` | `data/text.ts` | Transformer Lab |
| `surfaces` | `experiments/optimizer-arena/functions.ts` | Optimizer Arena |
| `experiments` | `app/experiments.ts` | navigation, home gallery, command palette |

`HyperSchema` (`{ kind: "number", min, max, log?, … } | { kind: "boolean", … }`) describes tunable parameters. `HyperControls` in `ui/controls.tsx` turns a schema into sliders and toggles, so a new optimizer's β or ε gets controls without any UI code.

## 3. Tensor and autograd (`core/tensor`)

- `Tensor` holds a row-major `Float32Array`, a shape and an optional gradient. Ops record their parents and a backward closure; `tensor.backward()` topologically sorts the graph, accumulates gradients and then frees the graph.
- Ops: element-wise arithmetic with broadcasting, unary math, `matmul` (2-D and batched), `reshape`, `permute`, `transpose`, reductions, `softmax`, fused `crossEntropy` (optional label smoothing), `embedding`, `layerNorm`, `dropout`, `causalMask` and the regression losses.
- `noGrad(fn)` runs inference without building a graph. `createRng(seed)` gives reproducible initialization and sampling.
- `ops.test.ts` checks every op's and every registered activation's gradient against finite differences, trains XOR with every optimizer, and makes a tiny GPT memorize a sequence. Any new op should add a gradient check there.

## 4. Neural networks (`core/nn`)

- `Module` registers parameters and child modules, and provides `parameters()`, `namedParameters()`, `train()`/`eval()`, `zeroGrad()`, `parameterCount()` and `stateDict()`/`loadStateDict()`.
- Layers: `Linear`, `Activation`, `Dropout`, `LayerNorm`, `Embedding`, `Sequential` (with per-layer activation tracing for visualization).
- `buildModel(spec)` turns a JSON `ModelSpec` (`{ inputSize, layers: [{ type: "dense", units }, { type: "activation", fn }, …] }`) into a `Sequential` through `layerTypes`.
- `transformer.ts`: `CausalSelfAttention` (can capture attention maps), pre-LN `TransformerBlock` with a GELU MLP, and `GPT` (token + position embeddings, blocks, final LayerNorm, LM head).

The neuroevolution experiment uses the separate, serializable MLP "genome" in `core/model` (schema-validated JSON, ONNX import/export) and `core/engine` (compiled JavaScript forward pass, optional WebNN graph). That format is designed for exchanging networks; the autograd modules are designed for training.

## 5. Experiments

An experiment is a folder in `src/experiments/` plus one `experiments.register({...})` call in `experiments/index.ts`:

```ts
experiments.register({
  id: "my-experiment",                 // route: #/my-experiment
  label: "My Experiment",
  tagline: "One line for the home gallery.",
  icon: SomeLucideIcon,
  accent: "#a3e635",
  tags: ["tag"],
  component: lazy(() => import("./my-experiment/MyExperiment")),
  preview: MyPreview,                   // optional animated card preview
});
```

Each experiment follows the same conventions:

- **State** lives in a zustand store owned by the experiment. Hot loops (training steps, simulations) live outside React in a plain object or a Worker, and the UI subscribes at frame rate.
- **Heavy work** stays off the main thread when it would block input: the Transformer Lab trains in `trainer.worker.ts` behind a typed message protocol (`protocol.ts`); environment sessions run in `playground/runtime/environment.worker.ts`. The Neural Lab trains on the main thread within a per-frame time budget, because its models are tiny and every frame is visualized.
- **Commands**: register actions with `useCommands(source, [{ id, label, group, icon, keys, run, enabled }])`. They appear in the ⌘K palette and get their keyboard shortcut automatically. Set `enabled: false` rather than showing a command that cannot run.
- **UI only offers what works.** Hide controls the current context cannot use (the WebNN backend selector only appears when `navigator.ml` exists), disable buttons with a tooltip saying why, and never add placeholders for features that do not exist yet.
- **Work on phones.** `useCompact()` (`ui/responsive.tsx`) is true on phones, portrait tablets and landscape phones; it also sets `<html data-layout="compact">` for CSS. In compact mode an experiment returns a `CompactPage`: a short toolbar plus a list of sections (`{ id, label, icon, render, scroll? }`) shown one at a time behind view tabs. Only the open section is mounted. Keep the toolbar to the transport and two or three headline numbers, and move other settings into a Setup section. Mark desktop-only pieces with `wide-only`.
- **Touch**: `tipProps(content)` tooltips are mouse-only so taps act rather than leave tooltips behind; pass `{ tap: true }` for purely explanatory text, which then reveals on tap. Canvas hovers use pointer events so a finger can scrub them; give interactive planes `touch-action: none` and charts `pan-y`.
- **Reuse the design system**: `Panel`, `Slider` (linear or log), `Select` (with previews), `Segmented`, `Toggle`, `HyperControls`, `Stat`, `LineChart`/`Legend`, `useSize` and `setupCanvas` for HiDPI canvases, and the color maps in `ui/canvas.ts`. Tooltips go through `tipProps(content)`.

### Current experiments

| Folder | Core pieces |
| --- | --- |
| `neural-lab/` | `engine.ts` (`LabSession`: model from the layer registry, ablation masks, regularization, gradient and update-ratio statistics, decision-grid traces), `runtime.ts` (frame loop), `store.ts` (config, URL sharing, run archive), views for the network, output, inspector and side panel |
| `optimizer-arena/` | `functions.ts` (surfaces written once over an `Alg<V>` interface, evaluated with plain numbers for rendering and with tensors for gradients), `race.ts` (racers wrapping real registered optimizers), `Surface3D.tsx` (three.js via react-three-fiber), `Contour.tsx` (d3-contour) |
| `transformer-lab/` | `trainer.worker.ts` (GPT + AdamW, gradient clipping, schedules, validation, sampling, attention and embedding probes), `store.ts` (worker client), `TransformerLab.tsx` |
| `evolution/` | `Evolution.tsx` (population grid, fitness chart, champion replay and export), `EnvironmentView.tsx` (renders `ctx.render` views), `CodeEditor.tsx` (lazy CodeMirror) |

## 6. Playground runtime and neuroevolution

User-authored environments run in a dedicated Worker per evaluation (`playground/runtime`). The environment owns the simulation and calls `ctx.network.predict(inputs)`, `ctx.render(view)`, `ctx.report(metrics)`, `ctx.step()` and `ctx.finish({ fitness })`. The engine (`training/neuroevolution`) owns the population: tournament selection, elitism, uniform crossover, Gaussian mutation, and bounded concurrent evaluation.

All candidates in a generation share one environment seed, `evaluationSeed(base, generation)`, so they are compared under identical conditions, and replaying a candidate with its seed reproduces its episode exactly.

The full environment contract is in [PLAYGROUND_API.md](PLAYGROUND_API.md). Environments must never implement population management; if an environment needs a special engine path, the abstraction is wrong.

## 7. Extension recipes

| To add… | Do this |
| --- | --- |
| an activation | `activations.register({ id, label, formula, f, df })`. `df(x, y)` receives input and output. `ops.test.ts` gradient-checks every registered activation automatically. |
| an optimizer | `optimizers.register({ id, label, color, update, hyper, create })`. `create(params, hyper)` returns `{ lr, step(), zeroGrad() }`. Registered inside `core/optim/index.ts`, the `elementwise` helper covers per-element update rules. The optimizer appears in the Neural Lab, the Arena and anywhere else optimizers are listed. |
| a learning-rate schedule | `schedules.register({ id, label, factor: (step, total) => multiplier })` |
| a loss | `losses.register({ id, label, task, formula, compute: (pred, targets) => Tensor })` |
| a 2-D dataset | `datasets2d.register({ id, label, task, classes, generate: (n, noise, rng) => Point[] })` in the domain ±6 |
| an input feature | `features.register({ id, label, f: (x, y) => number })` |
| a loss landscape | `surfaces.register({ id, label, formula, domain, start, minima, lr, f: (A, x, y) => … })`. Write `f` with the `A` operations only and it works for both rendering and autograd. |
| a text corpus | `corpora.register({ id, label, hint, probe, generate: () => string })` |
| a layer type | `layerTypes.register({ id, label, build: (spec, inFeatures, ctx) => ({ module, outFeatures }) })`, then use it in a `ModelSpec` |
| a tensor op | Implement forward and backward with `makeResult` in `core/tensor/ops.ts` and add a finite-difference test. |
| an environment | Add a `*.environment.js` under `playground/examples` and list it in `playground/templates.ts`. |
| an experiment | Create a folder and register it (section 5). |

## 8. Deployment

- Vite builds static assets with `base: "/webnn-playground/"`. Routing is hash-based (`#/lab`), so GitHub Pages needs no rewrites.
- Each experiment is its own lazy chunk; three.js and CodeMirror load only with the views that use them.
- `.github/workflows/ci.yml` runs tests and the build on pull requests to `main`; `deploy.yml` builds and publishes `dist/` to GitHub Pages on pushes to `main`.
