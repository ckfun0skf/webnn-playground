import type { ReactNode } from "react";
import type { TokenTrace } from "../../../training/gpt/protocol";
import { divergingCss } from "../../../ui/canvas";
import { tipProps } from "../../../ui/controls";
import { showToken } from "./TokenizerStep";

const SHOWN = 24;

function maxAbs(a: ArrayLike<number>): number {
  let m = 1e-9;
  for (let i = 0; i < a.length; i += 1) m = Math.max(m, Math.abs(a[i]));
  return m;
}

/** A vector as a row of colored cells: blue negative, orange positive. */
function Strip({ values, label }: { values: Float32Array; label: string }) {
  const m = maxAbs(values);
  return (
    <div className="insp-strip" aria-label={label}>
      {Array.from(values, (v, i) => (
        <i key={i} style={{ background: divergingCss(v / m) }} />
      ))}
    </div>
  );
}

/** MLP neurons as a grid of lights: brighter = more active. */
function Neurons({ values }: { values: Float32Array }) {
  const m = maxAbs(values);
  const active = Array.from(values).filter((v) => v > m * 0.5).length;
  return (
    <div className="insp-neurons-wrap">
      <div className="insp-neurons" style={{ gridTemplateColumns: `repeat(${Math.min(64, Math.ceil(values.length / 4))}, 1fr)` }}>
        {Array.from(values, (v, i) => (
          <i key={i} style={{ opacity: 0.12 + 0.88 * Math.max(0, v / m) }} />
        ))}
      </div>
      <span className="insp-note">
        {active} of {values.length} neurons fire strongly
      </span>
    </div>
  );
}

/** Each head's attention over the last context tokens, plus where it looks most. */
function Attention({ weights, heads, context }: { weights: Float32Array; heads: number; context: string[] }) {
  const T = context.length;
  const from = Math.max(0, T - SHOWN);
  return (
    <div className="insp-attn">
      {Array.from({ length: heads }, (_, h) => {
        const row = weights.subarray(h * T, (h + 1) * T);
        let best = 0;
        for (let j = 1; j < T; j += 1) if (row[j] > row[best]) best = j;
        const m = row[best] || 1;
        return (
          <div key={h} className="insp-head">
            <span className="insp-head-name mono">H{h + 1}</span>
            <div className="insp-head-cells" style={{ gridTemplateColumns: `repeat(${T - from}, 1fr)` }}>
              {Array.from(row.subarray(from), (w, j) => (
                <i key={j} style={{ opacity: 0.08 + 0.92 * (w / m) }} {...tipProps(`“${showToken(context[from + j])}”: ${Math.round(w * 100)}%`)} />
              ))}
            </div>
            <span className="insp-head-focus">
              <span className="tok mini">{showToken(context[best])}</span>
              <span className="mono muted">{Math.round(row[best] * 100)}%</span>
            </span>
          </div>
        );
      })}
    </div>
  );
}

function Stage({ i, title, sub, children, tour }: { i: number; title: string; sub?: ReactNode; children: ReactNode; tour?: string }) {
  return (
    <section className="insp-stage" style={{ "--i": i } as React.CSSProperties} data-tour={tour}>
      <span className="insp-node" />
      <header>
        <b>{title}</b>
        {sub && <span className="muted">{sub}</span>}
      </header>
      {children}
    </section>
  );
}

/**
 * The network in action: one next-token decision, followed from the tokens it sees, through
 * every layer's attention heads and neurons, to the probabilities it ends with.
 */
export function Inspector({ trace, layer, onLayer: setLayer }: { trace: TokenTrace; layer: number | "all"; onLayer: (l: number | "all") => void }) {
  const L = trace.attention.length;
  const T = trace.context.length;
  const shownCtx = trace.context.slice(Math.max(0, T - SHOWN));
  const layers = layer === "all" ? Array.from({ length: L }, (_, l) => l) : [layer];
  const maxP = trace.top[0]?.p || 1;

  return (
    <div className="insp">
      <Stage i={0} title="Reads" sub={`the last ${T} tokens it can see`}>
        <div className="token-flow insp-context">
          {T > SHOWN && <span className="muted">…</span>}
          {shownCtx.map((t, j) => (
            <span key={j} className={`tok ${j === shownCtx.length - 1 ? "now" : ""}`}>
              {showToken(t)}
            </span>
          ))}
        </div>
      </Stage>

      <Stage i={1} title="Embeds" sub={`“${showToken(trace.context[T - 1])}” and its position become ${trace.embedding.length} numbers`}>
        <Strip values={trace.embedding} label="Embedding" />
      </Stage>

      {L > 1 && (
        <div className="insp-layer-pick">
          <button className={layer === "all" ? "on" : ""} onClick={() => setLayer("all")}>
            All layers
          </button>
          {Array.from({ length: L }, (_, l) => (
            <button key={l} className={layer === l ? "on" : ""} onClick={() => setLayer(l)}>
              {l + 1}
            </button>
          ))}
        </div>
      )}

      {layers.map((l) => (
        <Stage key={l} i={2 + l} title={`Layer ${l + 1}`} sub="looks back, then thinks" tour={l === 0 ? "gpt-layer" : undefined}>
          <div className="insp-sub">
            <span className="insp-label" {...tipProps("Each head decides how much to borrow from every earlier token. Brighter = more attention.", { tap: true })} data-info>
              Attention heads
            </span>
            <Attention weights={trace.attention[l]} heads={trace.heads} context={trace.context} />
          </div>
          <div className="insp-sub">
            <span className="insp-label" {...tipProps("The feed-forward part: 4× as many neurons as the embedding size, each detecting a pattern.", { tap: true })} data-info>
              Neurons
            </span>
            <Neurons values={trace.hidden[l]} />
          </div>
          <div className="insp-sub">
            <span className="insp-label" {...tipProps("The running summary passed to the next layer (the residual stream).", { tap: true })} data-info>
              Passes on
            </span>
            <Strip values={trace.residual[l]} label={`Layer ${l + 1} output`} />
          </div>
        </Stage>
      ))}

      <Stage i={2 + L} title="Predicts" sub="how likely each next token is" tour="gpt-prediction">
        <div className="insp-top">
          {trace.top.map((t, k) => (
            <div key={k} className={`insp-bar ${t.token === trace.chosen ? "chosen" : ""}`}>
              <span className="tok mini">{showToken(t.token)}</span>
              <div className="insp-bar-track">
                <i style={{ width: `${(t.p / maxP) * 100}%` }} />
              </div>
              <span className="mono">{(t.p * 100).toFixed(t.p < 0.1 ? 1 : 0)}%</span>
            </div>
          ))}
          {!trace.top.some((t) => t.token === trace.chosen) && (
            <div className="insp-bar chosen">
              <span className="tok mini">{showToken(trace.chosen)}</span>
              <div className="insp-bar-track">
                <i style={{ width: `${(trace.chosenP / maxP) * 100}%` }} />
              </div>
              <span className="mono">{(trace.chosenP * 100).toFixed(1)}%</span>
            </div>
          )}
        </div>
        <span className="insp-note">
          Picked <span className="tok mini">{showToken(trace.chosen)}</span> — chance plays a part, set by the temperature.
        </span>
      </Stage>
    </div>
  );
}
