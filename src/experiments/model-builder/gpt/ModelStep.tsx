import { useEffect } from "react";
import { Cpu, Gauge, MemoryStick } from "lucide-react";
import { trainStepFlops } from "../../../training/gpt/protocol";
import { Segmented, tipProps } from "../../../ui/controls";
import { gptClient, useGpt, type ModelShape } from "./store";
import { useTokenizer } from "./TokenizerStep";

export const PRESETS: { id: string; label: string; shape: ModelShape }[] = [
  { id: "tiny", label: "Tiny", shape: { dim: 16, layers: 1, heads: 2, context: 32 } },
  { id: "small", label: "Small", shape: { dim: 32, layers: 2, heads: 4, context: 48 } },
  { id: "medium", label: "Medium", shape: { dim: 64, layers: 3, heads: 4, context: 64 } },
  { id: "large", label: "Large", shape: { dim: 96, layers: 4, heads: 6, context: 96 } },
  { id: "xl", label: "Extra large", shape: { dim: 128, layers: 6, heads: 8, context: 128 } },
];

/** Exact parameter count of the GPT built by the trainer. */
export function gptParams(s: ModelShape, vocab: number): number {
  const D = s.dim;
  const block = 2 * D + 4 * (D * D + D) + 2 * D + (D * 4 * D + 4 * D) + (4 * D * D + D);
  return vocab * D + s.context * D + s.layers * block + 2 * D + (D * vocab + vocab);
}

/** Seconds to train `steps` steps on this device, from the measured speed. */
export function estimateSeconds(s: ModelShape, vocab: number, batch: number, steps: number, flopsPerMs: number): number {
  return (trainStepFlops({ ...s, batch }, vocab) / flopsPerMs / 1000) * steps;
}

export const formatDuration = (sec: number) => (sec < 60 ? `${Math.max(1, Math.round(sec))} s` : sec < 3600 ? `${Math.round(sec / 60)} min` : `${(sec / 3600).toFixed(1)} h`);

export const formatCount = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

const TIME_BUDGET = 240;
const same = (a: ModelShape, b: ModelShape) => a.dim === b.dim && a.layers === b.layers && a.heads === b.heads && a.context === b.context;

export function recommendedPreset(vocab: number, batch: number, steps: number, flopsPerMs: number | null): string {
  if (!flopsPerMs) return "small";
  const fit = PRESETS.filter((p) => estimateSeconds(p.shape, vocab, batch, steps, flopsPerMs) <= TIME_BUDGET);
  return (fit.at(-1) ?? PRESETS[0]).id;
}

export function ModelStep() {
  const { shape, setShape, training, flopsPerMs } = useGpt();
  const { tokenizer } = useTokenizer();
  const V = tokenizer?.vocab.length ?? 256;
  const recommended = recommendedPreset(V, training.batch, training.steps, flopsPerMs);
  const threads = navigator.hardwareConcurrency || null;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? null;

  useEffect(() => {
    if (!flopsPerMs) gptClient.benchmark();
  }, [flopsPerMs]);

  const setDim = (dim: number) => {
    const heads = [8, 6, 4, 2, 1].find((h) => dim % h === 0 && h <= Math.max(1, shape.heads)) ?? 1;
    setShape({ dim, heads });
  };
  const headOptions = [1, 2, 4, 6, 8].filter((h) => shape.dim % h === 0 && shape.dim / h >= 4);

  return (
    <div className="gpt-model">
      <div className="device" data-tour="gpt-device">
        <span className="device-title">This device</span>
        {threads && (
          <span {...tipProps("Processor threads available to the browser")}>
            <Cpu size={14} /> {threads} threads
          </span>
        )}
        {memory && (
          <span {...tipProps("Approximate memory reported by the browser")}>
            <MemoryStick size={14} /> ≈{memory} GB
          </span>
        )}
        <span {...tipProps("Measured by training a small model in a background thread")}>
          <Gauge size={14} /> {flopsPerMs ? `${(flopsPerMs / 1e6).toFixed(2)} GFLOP/s measured` : "Measuring speed…"}
        </span>
      </div>

      <div className="preset-grid" role="radiogroup" data-tour="gpt-presets">
        {PRESETS.map((p) => {
          const sec = flopsPerMs ? estimateSeconds(p.shape, V, training.batch, training.steps, flopsPerMs) : null;
          const on = same(p.shape, shape);
          return (
            <button key={p.id} role="radio" aria-checked={on} className={`preset ${on ? "selected" : ""} ${sec && sec > TIME_BUDGET * 3 ? "slow" : ""}`} onClick={() => setShape(p.shape)}>
              <span className="preset-head">
                <b>{p.label}</b>
                {p.id === recommended && flopsPerMs && <span className="preset-badge">Best fit</span>}
              </span>
              <span className="preset-dims mono">
                {p.shape.dim}-d · {p.shape.layers} layer{p.shape.layers > 1 ? "s" : ""}
              </span>
              <span className="muted">{formatCount(gptParams(p.shape, V))} numbers</span>
              <span className="preset-time">{sec ? `≈ ${formatDuration(sec)} to train` : "…"}</span>
            </button>
          );
        })}
      </div>

      <div className="panel gpt-shape">
        <div className="field" data-tour="gpt-embedding">
          <span className="field-label">
            <span {...tipProps("Each token is turned into this many numbers. More numbers can hold more meaning.", { tap: true })} data-info>
              Embedding size
            </span>
            <span className="field-value">{shape.dim}</span>
          </span>
          <Segmented value={shape.dim} onChange={setDim} options={[16, 24, 32, 48, 64, 96, 128].map((v) => ({ value: v, label: String(v) }))} />
          <div className="embed-strip" aria-hidden>
            {Array.from({ length: shape.dim }, (_, i) => (
              <i key={i} style={{ "--v": Math.sin(i * 2.3 + 1) * Math.cos(i * 0.7) } as React.CSSProperties} />
            ))}
          </div>
          <span className="muted small">“ the” → {shape.dim} numbers</span>
        </div>
        <div className="field">
          <span className="field-label">
            <span {...tipProps("Transformer blocks stacked on top of each other. Each one looks back at earlier tokens, then thinks.", { tap: true })} data-info>
              Layers
            </span>
          </span>
          <Segmented value={shape.layers} onChange={(layers) => setShape({ layers })} options={[1, 2, 3, 4, 6].map((v) => ({ value: v, label: String(v) }))} />
        </div>
        <div className="field">
          <span className="field-label">
            <span {...tipProps("Attention heads per layer: each head can look for a different kind of clue in the earlier text.", { tap: true })} data-info>
              Attention heads
            </span>
          </span>
          <Segmented value={shape.heads} onChange={(heads) => setShape({ heads })} options={headOptions.map((v) => ({ value: v, label: String(v) }))} />
        </div>
        <div className="field">
          <span className="field-label">
            <span {...tipProps("How many earlier tokens the network can see when it picks the next one.", { tap: true })} data-info>
              Context
            </span>
            <span className="field-value">{shape.context} tokens</span>
          </span>
          <Segmented value={shape.context} onChange={(context) => setShape({ context })} options={[16, 32, 48, 64, 96, 128].map((v) => ({ value: v, label: String(v) }))} />
        </div>
        <div className="network-facts">
          <span>
            <b className="mono">{gptParams(shape, V).toLocaleString()}</b> numbers to learn
          </span>
          {flopsPerMs && (
            <span>
              <b className="mono">≈ {formatDuration(estimateSeconds(shape, V, training.batch, training.steps, flopsPerMs))}</b> for {training.steps.toLocaleString()} steps
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
