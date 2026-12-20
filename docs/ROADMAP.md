# Roadmap

The project is built from working vertical slices. Each item lands with tests for its core behavior and is exposed in the UI only once it works end to end.

## Done

### Foundation
- [x] Static React + TypeScript + Vite app deployable to GitHub Pages (hash routing, lazy experiment chunks).
- [x] CI (tests + build on pull requests) and Pages deployment workflow.
- [x] Plugin registries for every extensible concept, with hyper-parameter schemas that generate UI controls.
- [x] App shell: experiment registry, home gallery with live previews, command palette and keyboard shortcuts, design system.

### ML core
- [x] Reverse-mode autograd tensor library (broadcasting, batched matmul, softmax/cross-entropy, LayerNorm, embeddings, dropout, causal masking), with finite-difference gradient tests.
- [x] `Module` system, declarative `ModelSpec` → model builder, Transformer blocks and a GPT.
- [x] Optimizers: SGD, Momentum/Nesterov, Adagrad, RMSProp, Adam, AdamW, Lion. LR schedules: constant, cosine, warmup-cosine, step.
- [x] Losses: cross-entropy (with label smoothing), MSE, MAE, Huber.
- [x] Serializable MLP genome with validation, JavaScript and optional WebNN inference, ONNX import/export.

### Experiments
- [x] **Neural Lab**: live MLP training on 2-D classification and regression data, per-neuron decision maps, weight/gradient edges, ablation, painting data, inspector (loss, gradient norms, update ratios, weight histograms over time, activation health), run archive, shareable links.
- [x] **Optimizer Arena**: optimizer races on classic loss surfaces in 3-D and contour views, with gradient noise and per-optimizer tuning.
- [x] **Transformer Lab**: GPT training in a Web Worker on built-in or custom text, live samples, attention explorer, next-token probabilities, embedding PCA.
- [x] **Neuroevolution**: editable environment code, live population view, bounded parallel evaluation in Workers, fitness curves, deterministic champion replay, JSON/ONNX export, optional WebNN backend.

## Next

### Research tools
- [ ] Persist runs and models in IndexedDB; compare runs across experiments.
- [ ] Export charts and run histories (PNG / CSV / JSON).
- [ ] Hyper-parameter sweeps with result grids.
- [ ] Loss-landscape slices of a real trained network (filter-normalized directions) in the Arena.

### Models and data
- [ ] Convolution and pooling ops; an image experiment (digits drawn in the browser, feature-map viewer).
- [ ] BPE tokenizer and larger corpora for the Transformer Lab; checkpoint save and load.
- [ ] Recurrent cells (RNN/GRU/LSTM) on the same autograd core.
- [ ] Code view of a `ModelSpec`, editable side by side with the visual builder.

### Performance
- [ ] WebGPU or WebNN execution for the tensor library's hot ops, with correctness checks against the JavaScript reference.
- [ ] Move Neural Lab training into a Worker for larger models.

### Neuroevolution
- [ ] Multi-episode evaluation per candidate to reduce fitness noise.
- [ ] More built-in environments (CartPole, pathfinding).
- [ ] Stronger isolation for running untrusted community environments.
