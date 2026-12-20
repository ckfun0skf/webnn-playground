import { useMemo } from "react";
import { Minus, Plus, X } from "lucide-react";
import { activations } from "../../../core/nn";
import { prepare, type Encoding } from "../../../data/table";
import { FunctionGlyph, Select, tipProps } from "../../../ui/controls";
import { useSize } from "../../../ui/canvas";
import { useBuilder } from "../store";
import { recommendHidden, type HiddenLayer } from "../trainer";
import { SaveButton } from "../../../library/SaveButton";
import { supervisedAsset } from "../library";

const MAX_UNITS = 128;
const MAX_LAYERS = 4;
/** Activations every tool can run (inference, neuroevolution, ONNX). */
const FRIENDLY = ["relu", "tanh", "sigmoid"];

export function parameterCount(inDim: number, hidden: HiddenLayer[], outDim: number): number {
  let n = 0;
  let prev = inDim;
  for (const h of [...hidden.map((l) => l.units), outDim]) {
    n += prev * h + h;
    prev = h;
  }
  return n;
}

/** Labelled sketch of the network: one node per input column, hidden neurons, one node per answer. */
export function NetworkDiagram({ enc, hidden }: { enc: Encoding; hidden: HiddenLayer[] }) {
  const [ref, size] = useSize<HTMLDivElement>();
  const W = Math.max(280, size.width);
  const H = Math.max(220, size.height);
  const inputs = enc.features.map((f) => (f.kind === "category" ? `${f.name} (${f.categories.length})` : f.name));
  const outputs = enc.target.kind === "category" ? enc.target.categories : enc.target.columns.map((c) => c.name);
  const MAX_SHOWN = 9;
  const cols = [inputs.length, ...hidden.map((h) => h.units), outputs.length];
  const shown = cols.map((n) => Math.min(n, MAX_SHOWN));
  const labelW = Math.min(150, W * 0.26);
  const x0 = labelW + 12;
  const x1 = W - labelW - 12;
  const xs = cols.map((_, i) => x0 + ((x1 - x0) * i) / Math.max(1, cols.length - 1));
  const r = Math.max(5, Math.min(11, (H - 60) / (Math.max(...shown) * 3.2)));
  const ys = shown.map((n) => Array.from({ length: n }, (_, k) => 34 + ((H - 52) * (k + 0.5)) / n));
  const truncate = (s: string, max: number) => (s.length > max ? `${s.slice(0, max - 1)}…` : s);
  const chars = Math.max(6, Math.floor(labelW / 7));

  return (
    <div className="net-diagram" ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Network diagram">
        {shown.slice(0, -1).map((_, c) =>
          ys[c].flatMap((ya, a) =>
            ys[c + 1].map((yb, b) => <line key={`${c}-${a}-${b}`} x1={xs[c]} y1={ya} x2={xs[c + 1]} y2={yb} className="net-edge" />),
          ),
        )}
        {ys.map((col, c) =>
          col.map((y, k) => {
            const kind = c === 0 ? "in" : c === cols.length - 1 ? "out" : "hidden";
            const more = k === MAX_SHOWN - 1 && cols[c] > MAX_SHOWN;
            return (
              <g key={`${c}-${k}`}>
                <circle cx={xs[c]} cy={y} r={r} className={`net-node ${kind}`} />
                {more && (
                  <text x={xs[c]} y={y + r + 12} className="net-more" textAnchor="middle">
                    +{cols[c] - MAX_SHOWN}
                  </text>
                )}
              </g>
            );
          }),
        )}
        {ys[0].map((y, k) => (
          <text key={k} x={xs[0] - r - 8} y={y + 4} textAnchor="end" className="net-label in">
            {truncate(inputs[k], chars)}
          </text>
        ))}
        {ys[ys.length - 1].map((y, k) => (
          <text key={k} x={xs[xs.length - 1] + r + 8} y={y + 4} className="net-label out">
            {truncate(outputs[k], chars)}
          </text>
        ))}
        {cols.map((n, c) => (
          <text key={c} x={xs[c]} y={16} textAnchor="middle" className="net-col">
            {c === 0 ? "Inputs" : c === cols.length - 1 ? (enc.task === "classification" ? "Answers" : "Output") : `Hidden ${c} · ${n}`}
          </text>
        ))}
      </svg>
    </div>
  );
}

export function NetworkStep() {
  const table = useBuilder((s) => s.table)!;
  const custom = useBuilder((s) => s.hidden);
  const setHidden = useBuilder((s) => s.setHidden);
  const data = useMemo(() => prepare(table), [table]);
  const recommended = useMemo(() => recommendHidden(data, data.n), [data]);
  const hidden = custom ?? recommended;
  const params = parameterCount(data.inDim, hidden, data.outDim);
  const options = activations.list((a) => FRIENDLY.includes(a.id)).map((a) => ({ value: a.id, label: a.label, hint: a.formula, preview: <FunctionGlyph f={a.f} size={18} /> }));

  const presets: { id: string; label: string; layers: HiddenLayer[] }[] = [
    { id: "small", label: "Small", layers: [{ units: 4, activation: "tanh" }] },
    { id: "recommended", label: "Recommended", layers: recommended },
    { id: "large", label: "Large", layers: [64, 64, 32].map((units) => ({ units, activation: "relu" })) },
  ];
  const same = (a: HiddenLayer[], b: HiddenLayer[]) => a.length === b.length && a.every((l, i) => l.units === b[i].units && l.activation === b[i].activation);
  const active = custom === null ? "recommended" : presets.find((p) => same(p.layers, hidden))?.id ?? "custom";
  const edit = (layers: HiddenLayer[]) => setHidden(same(layers, recommended) ? null : layers);
  const update = (l: number, patch: Partial<HiddenLayer>) => edit(hidden.map((h, i) => (i === l ? { ...h, ...patch } : h)));

  return (
    <div className="network-step">
      <NetworkDiagram enc={data} hidden={hidden} />
      <div className="network-controls">
        <div className="field">
          <span className="field-label">Size</span>
          <div className="segmented" role="radiogroup">
            {presets.map((p) => (
              <button key={p.id} role="radio" aria-checked={active === p.id} className={active === p.id ? "on" : ""} onClick={() => edit(p.layers)}>
                {p.label}
              </button>
            ))}
            {active === "custom" && (
              <button role="radio" aria-checked className="on">
                Custom
              </button>
            )}
          </div>
        </div>
        <div className="arch-list">
          {hidden.map((h, l) => (
            <div key={l} className="arch-row">
              <span className="arch-name">Hidden {l + 1}</span>
              <div className="arch-units">
                <button className="icon-btn" aria-label="Fewer neurons" disabled={h.units <= 1} onClick={() => update(l, { units: Math.max(1, h.units > 8 ? Math.round(h.units / 2) : h.units - 1) })}>
                  <Minus size={15} />
                </button>
                <span className="mono" {...tipProps("Neurons in this layer")}>{h.units}</span>
                <button className="icon-btn" aria-label="More neurons" disabled={h.units >= MAX_UNITS} onClick={() => update(l, { units: Math.min(MAX_UNITS, h.units >= 8 ? h.units * 2 : h.units + 1) })}>
                  <Plus size={15} />
                </button>
              </div>
              <div className="arch-act">
                <Select value={h.activation} onChange={(v) => update(l, { activation: v })} options={options} />
              </div>
              <button className="icon-btn" aria-label="Remove layer" onClick={() => edit(hidden.filter((_, i) => i !== l))}>
                <X size={15} />
              </button>
            </div>
          ))}
          {hidden.length < MAX_LAYERS && (
            <button className="btn" onClick={() => edit([...hidden, { units: hidden.at(-1)?.units ?? 8, activation: hidden.at(-1)?.activation ?? "relu" }])}>
              <Plus size={14} /> Add hidden layer
            </button>
          )}
          {!hidden.length && <p className="muted small">With no hidden layer the network can only draw straight lines between answers.</p>}
        </div>
        <div className="network-facts">
          <span>
            <b className="mono">{params.toLocaleString()}</b> numbers to learn
          </span>
          <span>
            <b className="mono">{data.n.toLocaleString()}</b> examples
          </span>
          <span className="spacer" />
          <SaveButton key={JSON.stringify(hidden)} label="Save design" tip="Save this untrained network to your library" make={supervisedAsset} />
        </div>
      </div>
    </div>
  );
}
