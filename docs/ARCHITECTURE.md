# Architecture

WebNN Playground is a static, client-only React application. Nothing runs on a server: training, inference and user-authored simulations execute in the browser's main thread or in Web Workers, and state lives in memory, `localStorage`, IndexedDB (the library) and the URL.

The design goal is **easy extension**. A neural network is one component among many: the same tensor library powers a 2-D MLP, an optimizer race and a GPT, and every capability is a registered plugin rather than a branch in a switch statement.

## 1. Layers

```
┌──────────────────────────────────────────────────────────────┐
│ app/          shell · router · command bus · home gallery   │
│ learn/        lesson tracks · coach overlay                 │
├──────────────────────────────────────────────────────────────┤
│ experiments/  learn · lab · library (in the navigation)      │
│               model-builder · neural-lab · optimizer-arena · │
│               transformer-lab · evolution (opened by lessons)│
├──────────────────────────────────────────────────────────────┤
│ workflow/     component SDK · built-in components · graph ·  │
│               runtime (gradient descent, neuroevolution)     │
├──────────────────────────────────────────────────────────────┤
│ library/      assets (IndexedDB) · asset actions · converters│
├───────────────────────────┬──────────────────────────────────┤
│ ui/  design system        │ data/  datasets · features ·     │
│ controls · charts · canvas│        corpora · tokenizers      │
├───────────────────────────┴──────────────────────────────────┤
│ core/  registry · tensor (autograd) · nn · optim · loss      │
│        model + engine (MLP genome, JS/WebNN inference, ONNX) │
├──────────────────────────────────────────────────────────────┤
│ playground/ sandboxed environment runtime                   │
│ training/   neuroevolution (GA) · gpt (trainer worker)      │
└──────────────────────────────────────────────────────────────┘
```

Rules:

- `core/` and `data/` never import React, the DOM or anything from `ui/`, `app/` or `experiments/`. They run unchanged in Web Workers and in tests.
- `ui/` is presentation only: controls, charts and canvas helpers with no knowledge of experiments.
- An experiment may import anything below it, but never another experiment. Tools meet in the library (section 6): one saves an asset, another registers an action for it. Shared engines live in `training/` (the GPT trainer worker serves both the Transformer Lab and the Model Builder).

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
| `corpora`, `tokenizers` | `data/text.ts` | Transformer Lab, Model Builder (language) |
| `generatorTemplates` | `data/generators.ts` | Model Builder "Write code" dialog |
| `builderMethods` | `experiments/model-builder/methods.ts` | Model Builder: one wizard per way of learning |
| `assetActions` | `library/actions.ts` | Library cards: what each tool can do with an asset |
| `tracks`, `lessons` | `learn/lessons.ts` (entries in `learn/catalog.ts`) | home learning path, coach, command palette |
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
  lessonOnly: true,                     // optional: only Learn opens it
});
```

The navigation, the home page and the command palette list Learn, the Lab and the Library. The single-purpose tools (Model Builder, Neural Lab, Optimizer Arena, Transformer Lab, Neuroevolution) are `lessonOnly`: guided lessons open them inside Learn, and their routes still work.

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
| `lab/` | The workflow Lab (section 8a): `store.ts` (the workflow, its worker, training settings, charts), `Canvas.tsx` (drag the background to pan; pinch, Ctrl + wheel or the buttons to zoom, Fit to see everything; drag components, wire output to input by drag or tap, tap a wire to remove it; components dragged in from the list drop where you let go), `Lab.tsx` (on a phone the canvas fills the screen and the list, the selected component's settings, training and templates slide up over it), `Inspector.tsx` (a component's name, settings, ports and code: built-in code is read-only with "Edit a copy of it"; your own code is editable), `RunPanel.tsx` (Train: settings, the best player at its game, the chart, and Apply; Run: play, ask or write with the weights the workflow holds), `connections.ts` (start a workflow from a library table, text or environment) |
| `learn/` | `Learn.tsx` (every subject and lesson in one place, and every lesson plays here: hands-on lessons on their own page, guided ones host their tool under the coach, with a bar to pick another lesson or leave; Next is always the next lesson in the path), `BackpropLesson.tsx` + `backprop.ts` (a hands-on lesson with its own page, listed in `players.ts`, and no formulas: each weight of a 1→2→1 network is a knob, the miss shows on a gauge, signal flows forward in cyan and blame flows back in amber. Wiggle each knob to find the one that matters most, send the blame back a layer at a time, guess which knob a learning step turns most, then watch the network learn six examples by itself), `stages.tsx` (the stages hands-on lessons play: each stage's problem, network, starting weights, and whether some weights fit the dots or none can; `mode` says how you work on it: drag the bars, follow the gradient arrows, step downhill with One step and Auto, or build the network a neuron at a time; `knobs` says which weights you drag, `findAnswer` finds the answer the way the stage teaches), `tinynet.ts` (a one-input network with hand-written backprop, plain gradient descent and Adam, small enough to show every weight; `fitNeuron` places one neuron's bend), `StageView.tsx` (story, plot, the bars you drag until the line turns green — let go on green to solve it — Reveal answer, One step and Auto, which give way to Next once solved, and the live network computing ŷ for the x you point at). Lessons and subjects are registered in `learn/catalog.ts`; a lesson has `load` (guided), `stages` (hands-on) or `player` (hands-on, its own page). `stages.test.ts` checks that every stage has an answer, or has none, as its story says. |
| `model-builder/` | `methods.ts` (method plug-ins and the `Flow` contract: steps, current step, which are open, what blocks Next), `supervised.tsx` + `steps/` (table → network → train → use), `gpt/` (text → tokenizer → model sized from a device benchmark → train → run, `Inspector.tsx`), `trainer.ts` (`TabularTrainer`: main-thread training in per-frame time slices), `DataGrid.tsx` (virtualized editable table with spreadsheet paste), `ImportDialog.tsx` (CSV column roles), `GeneratorDialog.tsx` (examples from code), `library.ts` + `connections.ts` (its side of the library) |
| `neural-lab/` | `engine.ts` (`LabSession`: model from the layer registry, ablation masks, regularization, gradient and update-ratio statistics, decision-grid traces), `runtime.ts` (frame loop), `store.ts` (config, URL sharing, run archive), views for the network, output, inspector and side panel |
| `optimizer-arena/` | `functions.ts` (surfaces written once over an `Alg<V>` interface, evaluated with plain numbers for rendering and with tensors for gradients), `race.ts` (racers wrapping real registered optimizers), `Surface3D.tsx` (three.js via react-three-fiber), `Contour.tsx` (d3-contour) |
| `transformer-lab/` | `store.ts` (client of `training/gpt/trainer.worker.ts`: GPT + AdamW, gradient clipping, schedules, validation, sampling, attention and embedding probes, per-token traces, weight export/import, device benchmark), `TransformerLab.tsx` |
| `evolution/` | `Evolution.tsx` (population grid, fitness chart, champion replay and export), `store.ts`, `EnvironmentView.tsx` (renders `ctx.render` views), `library.tsx` + `connections.ts` (save champions and environments, start from a saved network) |

## 6. Library: how tools connect

The library (`src/library/`) is the hub. Tools never call each other; they exchange **assets**:

| Kind | Body | Made by |
| --- | --- | --- |
| `network` | `mlp`: portable dense network (`core/model`) plus its ports, and, when trained on a table, the encoder and the table; or `gpt`: config, training text, weights, vocabulary | Model Builder (designs, supervised, language), Neuroevolution (champions), ONNX import |
| `dataset` | a `DataTable` (columns with input/output roles, rows) | Model Builder, CSV import |
| `text` | a string | Model Builder, text import |
| `code` | an `environment` module (exports `sessionStart`, reports fitness) or a `generator` (exports `generate`) | Neuroevolution, the code dialog, `.js` import |

- `store.ts` keeps metadata in memory and bodies in IndexedDB (`db.ts`), so listing never loads weights. `SaveButton` saves from anywhere and links to the item.
- `actions.ts`: tools register `assetActions` (`{ kinds, applies(meta), run(asset) }`). The library shows every action that applies to a card. Registrations live in each tool's `connections.ts`, imported eagerly by `experiments/index.ts`; they import the tool's modules only when run.
- `convert.ts`: `moduleToMlp` / `loadMlpIntoModule` move weights between the autograd `Sequential` and the portable format. `foldEncoding` rewrites a network trained on standardized columns into one that takes and returns plain numbers, by folding input scaling into the first layer and output scaling into the last. That is what lets a supervised network play an environment.
- Metadata carries `inputs`/`outputs` and `encoded`, so actions can decide fit without loading bodies (for example, "Evolve from it" only appears when an environment template has the same input and output counts).

`library/connected.test.ts` checks a full chain: a generator writes examples, a network trains on them, the folded network balances the pole in the cart-pole environment far better than a fixed policy.

### Examples from code

`data/generator.ts` runs a generator module in a worker with a time limit. `generate({ random, count })` returns an array of examples (objects; each key becomes a column; `export const outputs = [...]` names the answer columns, otherwise the last column is the answer) or a string of text. `tableToText` turns a table into one line per example, `inputs → answer`, which a language model learns by predicting the next token.

## 7. Guided learning

- A lesson (`learn/lessons.ts`) is a list of steps: `{ title, body, experiment?, target?, task?, done?(), enter?(), view? }`. `target` names a `data-tour="…"` attribute to spotlight; `done()` is polled to check off the task; `enter()` prepares state; `view` opens a section on phones.
- Lesson steps live next to the tool they teach (`experiments/<id>/lessons.tsx`) and load lazily; `learn/catalog.ts` registers tracks and lessons. A track appears on the home page once it has a lesson.
- `Coach.tsx` renders the spotlight and the card, navigates to the lesson's tool, and stores progress (`learn/store.ts`).

## 8a. The workflow Lab (`src/workflow`)

An AI in the Lab is a graph of **components**. Each one is a plain JavaScript module, the same shape whether it is built in or written by the user:

```js
export default {
  label: "My layer",
  category: "network",            // examples · language · network · goal · world · custom
  summary: "What it does, in a line.",
  inputs:  [{ name: "in",  type: "vectors" }],      // text · tokens · vectors · targets · image
  outputs: [{ name: "out", type: "vectors" }],
  props: { size: { kind: "number", label: "Neurons", default: 8, min: 1, max: 128, card: true } },
  wants: (props, outputsWanted) => ({}),           // optional: ask an input for a size
  create({ props, inputs, nn }) {                  // inputs: what arrives (size, vocab, labels…)
    const w = nn.param([inputs.in.size, props.size], "xavier");
    const b = nn.param([props.size], "zeros");
    return {
      outputs: { out: { size: props.size } },
      info: [`${inputs.in.size} → ${props.size}`],
      forward: ({ in: x }) => ({ out: nn.act("tanh", nn.add(nn.matmul(x, w), b)) }),
      view: ({ input, output }) => ({ kind: "heatmap", rows: inputs.in.size, cols: props.size, values: w.data }),
      // optional: learns ("both" | "gradient" | "evolution" | "none"), mutate(weights, random, rate, strength)
    };
  },
};
```

- **Settings (`props`)** are the component's attributes, defined in its code: `number`, `select`, `boolean`, `text` (optionally `multiline`), `color` and `source` (data looked up before building). Each copy of the component on the canvas keeps its own values and its own name; the Lab draws a field for each, with `hint` under it, and `card: true` also shows the value on the component's card.
- **Views (`view`)** are how a component shows itself. `view({ input, output, inputs, outputs })` returns a picture (or a list of them) as plain data: `network` (neurons in columns joined by their weights, lit by one example), `heatmap`, `image`, `bars` (with one `highlight`), `game` (a world's last `ctx.render`, given to `view` as `frame`), or a free `drawing` of circles, lines, rects and text. Colours may be numbers from −1 to 1, which the Lab paints blue to orange. The runtime calls `view` beside the component's code in the worker — on a fixed example when the workflow has examples, else on what it last saw (a game, a shared screen's frame) — and sends the pictures every 0.4 s while training; `ViewPicture.tsx` draws the first on the component's card and all of them in its settings. No component code runs on the page. A view that throws shows its error in the settings and changes nothing else.
- **`sdk.ts`** defines the contract: port types, prop kinds, the instance a component returns. A component can be a data source (`data`, `sample`), a layer (`forward`), a goal (`loss`, `answer`, `ask`/`decode` for writing), or a game world (`world`: an environment module from the Library or the templates, which calls the network and reports fitness).
- **`toolkit.ts`** gives `create` its `nn`: tensor ops with autograd, `param`, `use(layer)` for the `core/nn` layers, activations, tokenizers (`text.build`) and table encoding. Every weight made through it is registered with the runtime.
- **`graph.ts`** holds the workflow document and its rules: which wires fit (matching types, no cycles except a world's `loop` input, one wire per input), and the order to run components in.
- **`runtime.ts`** builds the graph by calling `create` in order, then offers what the graph supports. A goal with a loss enables gradient descent (Adam, gradient clipping), and a world enables neuroevolution: the genome is the weights of every component that `learns` by evolution, mutated by each component's own `mutate` or by Gaussian noise, with tournament selection, uniform crossover and elites, and one seed per generation. A component with `learns: "none"`, such as the screen encoder, has no weights to evolve.
- **Screens.** A world whose template has `screen: { width, height }` shows only pixels on its `screen` output (`image`) and reports fitness only when the game ends; the screen encoder turns those pixels into numbers for a network. `pixel-catch.environment.js` is the example.
- **Training and running are separate.** The worker holds two runtimes: the *workflow*, with the weights it has now, and a *copy in training*, made from those weights when Train is pressed. `apply` puts the copy's weights (the champion's, after neuroevolution) into the workflow; until then nothing the workflow does changes. The Lab keeps applied weights between visits (`lab/applied.ts`) and gives them back to every component that still fits them after an edit. Run plays the workflow in its world in real time (`Runtime.play` with `onFrame`), sending each frame and the pictures of that moment; asking and writing use the workflow too.
- **Watching training.** Generations go by faster than games can be watched, so `RunPanel.tsx` plays one best game through, then the latest. `watch` off sends no games or pictures; `pace` slows training to so many steps a second, or shows every generation's best game in full before the next one breeds. Population, elites, mutation, games per player, a stopping point and the world's own number parameters (`playgroundDefinition.parameters`) are settings.
- **Your own examples.** A `table` source can be picked, typed in or imported from CSV (`lab/TableDialog.tsx`, sharing the Model Builder's grid). They are saved to the Library, and built-in tables are copied, never changed.
- **Live games.** Some games can only be watched: you share their window (`getDisplayMedia`), and the AI sees pixels and presses keys. Three components make that a workflow. *Shared screen* has `feed`: the Lab fills its output with each shrunk frame (`lab/screen.ts`). *Referee* has `referee: true`: in its `forward` it calls `run.game.start()` and `run.game.over(fitness)` — by default a screen that stays still means game over, and the score is how long the game lasted; a copy can read a score off the screen instead. *Press keys* has `keys`: the move with the biggest number picks a key. A workflow with a feed and a referee learns by neuroevolution live (`Runtime.tick`): each player in the population plays one game in turn, and when the last game of a generation ends the best breed the next. A page can't press keys in other apps, so the keys go out on a `BroadcastChannel` to `public/practice-game.html` (Dodge), a game that takes them; share its window to try it.
- **Saving.** `Runtime.weights()` / `setWeights()` move every component's weights (the best player's, after neuroevolution). The Lab saves a workflow with its weights to the Library as a `network` asset of format `workflow`, and "Open in the Lab" restores both.
- **`worker.ts`** runs builds and training off the main thread (`protocol.ts`), loading user component code as a module from a blob URL. Code that fails to load becomes a component that reports the error on its node.
- **`templates.ts`** has the starting workflows (examples → network → answers; a tiny GPT; evolve a Snake player; play from the screen) and **`sources.ts`** resolves the samples, corpora, environments and Library items a component's `source` prop can point at.

`runtime.test.ts` trains each template end to end: examples, GPT, Snake, pixels through the encoder, and a live screen whose referee scores each game; and it saves and restores weights.

## 8. Playground runtime and neuroevolution

User-authored environments run in a dedicated Worker per evaluation (`playground/runtime`). The environment owns the simulation and calls `ctx.network.predict(inputs)`, `ctx.render(view)`, `ctx.report(metrics)`, `ctx.step()` and `ctx.finish({ fitness })`. The engine (`training/neuroevolution`) owns the population: tournament selection, elitism, uniform crossover, Gaussian mutation, and bounded concurrent evaluation.

All candidates in a generation share one environment seed, `evaluationSeed(base, generation)`, so they are compared under identical conditions, and replaying a candidate with its seed reproduces its episode exactly.

The full environment contract is in [PLAYGROUND_API.md](PLAYGROUND_API.md). Environments must never implement population management; if an environment needs a special engine path, the abstraction is wrong.

## 9. Extension recipes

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
| an environment | Add a `*.environment.js` under `playground/examples` and list it in `playground/templates.ts`. Its `ctx.finish({ fitness })` is all neuroevolution needs. |
| a way of learning in the Model Builder | `builderMethods.register({ id, label, method, icon, body, uses, useFlow, sources })`. `useFlow()` returns `{ steps, step, setStep, open, blocker }`; or give `route` to send the method to another tool. |
| an example generator | Add a `*.generator.js` under `data/generators` and register it in `data/generators.ts`. |
| a connection between tools | `assetActions.register({ id, label, icon, kinds, applies, run })` in the tool's `connections.ts`. |
| a lesson | Guided: write its steps in `experiments/<id>/lessons.tsx`, tag the elements it points at with `data-tour`, and register it in `learn/catalog.ts` with `load`. Hands-on: add stages to `experiments/learn/stages.tsx` and register a lesson with `stages`, or write a page, list it in `experiments/learn/players.ts` and register a lesson with `player`. All appear on the Learn page and the home page. |
| a Lab component | Built in: add a `*.component.js` under `workflow/components` and list it in `workflow/builtins.ts`. Users write their own in the Lab ("Write a new component" or "Edit a copy of it"). |
| an experiment | Create a folder and register it (section 5). |

## 10. Deployment

- Vite builds static assets with `base: "/webnn-playground/"`. Routing is hash-based (`#/lab`), so GitHub Pages needs no rewrites.
- Each experiment is its own lazy chunk; three.js and CodeMirror load only with the views that use them.
- `.github/workflows/ci.yml` runs tests and the build on pull requests to `main`; `deploy.yml` builds and publishes `dist/` to GitHub Pages on pushes to `main`.
