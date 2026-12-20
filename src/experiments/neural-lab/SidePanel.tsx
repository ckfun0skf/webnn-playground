import { useEffect, useRef } from "react";
import { Database, Dices, Layers, Minus, Plus, SlidersHorizontal, X } from "lucide-react";
import { losses } from "../../core/loss";
import { activations, initializers } from "../../core/nn";
import { optimizers } from "../../core/optim";
import { defaultsOf } from "../../core/registry";
import { createRng } from "../../core/tensor";
import { datasets2d, DOMAIN } from "../../data/datasets2d";
import { CLASS_COLORS, divergingCss } from "../../ui/canvas";
import { FunctionGlyph, HyperControls, Panel, Segmented, Select, Slider, tipProps } from "../../ui/controls";
import { useCompact } from "../../ui/responsive";
import { MAX_LAYERS, MAX_UNITS, SPEEDS, useLab } from "./store";

function DatasetThumb({ id }: { id: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    const ctx = c.getContext("2d")!;
    const ds = datasets2d.get(id);
    const pts = ds.generate(220, 0.25, createRng(3));
    ctx.clearRect(0, 0, c.width, c.height);
    for (const p of pts) {
      ctx.fillStyle = ds.task === "classification" ? CLASS_COLORS[p.label % 4] : divergingCss(p.label);
      ctx.beginPath();
      ctx.arc(((p.x + DOMAIN) / (2 * DOMAIN)) * c.width, ((DOMAIN - p.y) / (2 * DOMAIN)) * c.height, 1.6, 0, Math.PI * 2);
      ctx.fill();
    }
    if (!pts.length) {
      ctx.strokeStyle = "rgba(148,163,184,0.35)";
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(8, 8, c.width - 16, c.height - 16);
    }
  }, [id]);
  return <canvas ref={ref} width={88} height={88} />;
}

/** Layer-by-layer architecture editor, used on phones where the network canvas is too small for inline controls. */
function ArchitecturePanel() {
  const hidden = useLab((s) => s.config.hidden);
  const set = useLab((s) => s.set);
  const update = (l: number, patch: Partial<{ units: number; activation: string }>) => set({ hidden: hidden.map((h, i) => (i === l ? { ...h, ...patch } : h)) }, true);
  const options = activations.list().map((a) => ({ value: a.id, label: a.label, hint: a.formula, preview: <FunctionGlyph f={a.f} size={18} /> }));
  return (
    <Panel title="Architecture" tour="lab-architecture" icon={<Layers size={13} />}>
      <div className="arch-list">
        {hidden.map((h, l) => (
          <div key={l} className="arch-row">
            <span className="arch-name mono">L{l + 1}</span>
            <div className="arch-units">
              <button className="icon-btn" aria-label="Remove neuron" disabled={h.units <= 1} onClick={() => update(l, { units: h.units - 1 })}>
                <Minus size={15} />
              </button>
              <span className="mono">{h.units}</span>
              <button className="icon-btn" aria-label="Add neuron" disabled={h.units >= MAX_UNITS} onClick={() => update(l, { units: h.units + 1 })}>
                <Plus size={15} />
              </button>
            </div>
            <div className="arch-act">
              <Select value={h.activation} onChange={(v) => update(l, { activation: v })} options={options} />
            </div>
            <button className="icon-btn" aria-label="Remove layer" onClick={() => set({ hidden: hidden.filter((_, i) => i !== l) }, true)}>
              <X size={15} />
            </button>
          </div>
        ))}
        {hidden.length < MAX_LAYERS && (
          <button className="btn" onClick={() => set({ hidden: [...hidden, { units: 4, activation: hidden.at(-1)?.activation ?? "tanh" }] }, true)}>
            <Plus size={14} /> Add layer
          </button>
        )}
      </div>
    </Panel>
  );
}

export function SidePanel() {
  const config = useLab((s) => s.config);
  const set = useLab((s) => s.set);
  const ds = datasets2d.get(config.dataset);
  const opt = optimizers.get(config.optimizer);
  const compact = useCompact();
  const speed = useLab((s) => s.speed);
  const setUi = useLab((s) => s.setUi);

  const chooseDataset = (id: string) => {
    const next = datasets2d.get(id);
    const patch: Partial<typeof config> = { dataset: id };
    if (next.task !== ds.task) patch.loss = losses.list((l) => l.task === next.task)[0].id;
    set(patch, true);
  };

  return (
    <aside className="lab-side">
      <Panel title="Data" tour="lab-data" icon={<Database size={13} />} actions={
        <button className="icon-btn sm" onClick={() => set({ seed: config.seed + 1 }, true)} {...tipProps("Resample data and weights")}>
          <Dices size={14} />
        </button>
      }>
        <div className="dataset-grid">
          {datasets2d.list().map((d) => (
            <button key={d.id} className={`dataset-tile ${d.id === config.dataset ? "on" : ""}`} onClick={() => chooseDataset(d.id)} {...tipProps(`${d.label} · ${d.task}${d.classes ? ` · ${d.classes} classes` : ""}`)}>
              <DatasetThumb id={d.id} />
              <span>{d.label}</span>
            </button>
          ))}
        </div>
        {config.dataset !== "blank" && (
          <div className="stack">
            <Slider label="Points" value={config.points} min={50} max={1000} step={10} onChange={(v) => set({ points: v }, true)} format={(v) => String(Math.round(v))} />
            <Slider label="Noise" value={config.noise} min={0} max={1.5} step={0.05} onChange={(v) => set({ noise: v }, true)} />
            <Slider label="Train split" value={config.trainRatio} min={0.1} max={1} step={0.05} onChange={(v) => set({ trainRatio: v }, true)} format={(v) => `${Math.round(v * 100)}%`} />
          </div>
        )}
      </Panel>

      {compact && <ArchitecturePanel />}

      <Panel title="Training" icon={<SlidersHorizontal size={13} />}>
        <div className="stack">
          {compact && (
            <div className="field">
              <span className="field-label">Speed</span>
              <Segmented value={speed} onChange={(v) => setUi({ speed: v })} options={SPEEDS} />
            </div>
          )}
          <Select
            label="Optimizer"
            value={config.optimizer}
            onChange={(id) => set({ optimizer: id, hyper: { ...defaultsOf(optimizers.get(id).hyper), lr: config.hyper.lr } }, false)}
            options={optimizers.list().map((o) => ({ value: o.id, label: o.label, hint: o.update, preview: <i className="dot" style={{ background: o.color }} /> }))}
          />
          <HyperControls schema={opt.hyper} values={config.hyper} onChange={(k, v) => set({ hyper: { ...config.hyper, [k]: v } }, false)} />
          <div className="field">
            <span className="field-label">Batch size</span>
            <Segmented value={config.batchSize} onChange={(v) => set({ batchSize: v }, false)} options={[1, 4, 16, 32, 64, 128].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <Select
            label="Loss"
            value={config.loss}
            onChange={(v) => set({ loss: v }, false)}
            options={losses.list((l) => l.task === ds.task).map((l) => ({ value: l.id, label: l.label, hint: l.formula }))}
          />
          <Select
            label="Weight init"
            value={config.init}
            onChange={(v) => set({ init: v }, true)}
            options={initializers.list().map((i) => ({ value: i.id, label: i.label, hint: i.hint }))}
          />
        </div>
      </Panel>

      <Panel title="Regularization">
        <div className="stack">
          <Slider label="L2 penalty" value={config.l2} min={0} max={0.05} step={0.0005} onChange={(v) => set({ l2: v }, false)} hint="Adds λ·w to every weight gradient (weight decay)" />
          <Slider label="L1 penalty" value={config.l1} min={0} max={0.02} step={0.0002} onChange={(v) => set({ l1: v }, false)} hint="Adds λ·sign(w): pushes weights to exactly zero" />
          <Slider label="Dropout" value={config.dropout} min={0} max={0.6} step={0.05} onChange={(v) => set({ dropout: v }, false)} hint="Randomly zeroes hidden activations during training" />
        </div>
      </Panel>
    </aside>
  );
}
