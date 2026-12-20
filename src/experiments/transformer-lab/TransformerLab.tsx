import { useEffect, useMemo, useRef, useState } from "react";
import { Boxes, MessageSquareText, Orbit, Pause, Play, RotateCcw, Settings2, Sparkles, TextCursorInput, TrendingDown } from "lucide-react";
import { useCommands } from "../../app/commands";
import { schedules } from "../../core/optim";
import { corpora } from "../../data/text";
import { sequential, setupCanvas, useSize } from "../../ui/canvas";
import { formatNumber, Panel, Segmented, Select, Slider, Stat, TipLabel, tipProps, useTip } from "../../ui/controls";
import { Legend, LineChart } from "../../ui/LineChart";
import { CompactPage, useCompact } from "../../ui/responsive";
import { client, useTL } from "./store";
import "./transformer.css";

const show = (c: string) => (c === " " ? "␣" : c === "\n" ? "↵" : c === "\t" ? "⇥" : c);

function charClass(c: string): string {
  if (/[aeiou]/i.test(c)) return "#f472b6";
  if (/[a-z]/i.test(c)) return "#8b7bff";
  if (/[0-9]/.test(c)) return "#fbbf24";
  if (/\s/.test(c)) return "#6b7489";
  return "#22d3ee";
}

/* ------------------------------------------------------------------ */

function Toolbar() {
  const { status, step, config, params, tokensPerSec, loss, valLoss, error, set } = useTL();
  const running = status === "running";
  const done = step >= config.steps;
  const canRun = (status === "ready" || running) && !done;
  const toggle = () => (running ? client.pause() : client.play());
  useCommands("transformer", [
    { id: "tl-play", label: running ? "Pause training" : "Start training", group: "Transformer Lab", icon: running ? Pause : Play, keys: "space", run: toggle, enabled: canRun },
    { id: "tl-reset", label: "Reinitialize model", group: "Transformer Lab", icon: RotateCcw, keys: "r", run: () => client.init() },
    { id: "tl-generate", label: "Generate continuation", group: "Transformer Lab", icon: Sparkles, keys: "g", run: () => client.generate(), enabled: status !== "loading" && status !== "error" },
    ...corpora.list().map((c) => ({ id: `tl-corpus-${c.id}`, label: `Corpus: ${c.label}`, group: "Transformer Lab", run: () => set({ corpus: c.id }, true) })),
  ]);
  const compact = useCompact();
  return (
    <div className={`panel ${compact ? "compact-toolbar" : "tl-toolbar"}`}>
      <div className="lab-transport">
        <button className="icon-btn" onClick={() => client.init()} {...tipProps(<TipLabel label="Reinitialize" keys="r" />)}>
          <RotateCcw size={17} />
        </button>
        <button className={`play-btn ${running ? "running" : ""}`} disabled={!canRun} onClick={toggle} {...tipProps(<TipLabel label={running ? "Pause" : "Train"} keys="space" />)}>
          {running ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
        </button>
      </div>
      <div className="tl-progress">
        <Stat label="Step" value={`${step}`} sub={compact ? undefined : `of ${config.steps}`} />
        <div className={`tl-bar ${compact ? "edge" : ""}`}>
          <span style={{ width: `${Math.min(100, (step / config.steps) * 100)}%` }} />
        </div>
      </div>
      <div className="spacer" />
      {status === "error" ? (
        <span className="chip" style={{ color: "var(--bad)", borderColor: "rgba(251,113,133,0.4)", minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} {...tipProps(error, { tap: true })}>
          {error}
        </span>
      ) : (
        <div className="lab-metrics">
          <Stat label="Train loss" value={loss.length ? formatNumber(loss[loss.length - 1]) : "—"} />
          <Stat label="Val loss" value={valLoss.length ? formatNumber(valLoss[valLoss.length - 1]) : "—"} />
          {!compact && <Stat label="Tokens / s" value={running ? Math.round(tokensPerSec).toLocaleString() : "—"} />}
          {!compact && <Stat label="Params" value={params.toLocaleString()} />}
        </div>
      )}
    </div>
  );
}

function ConfigPanel() {
  const { config, set, vocab, trainTokens } = useTL();
  const custom = config.corpus === "custom";
  const [draft, setDraft] = useState(config.customText);
  return (
    <aside className="tl-side">
      <Panel title="Corpus" icon={<MessageSquareText size={13} />}>
        <div className="stack">
          <Select
            value={config.corpus}
            onChange={(v) => set({ corpus: v }, true)}
            options={[
              ...corpora.list().map((c) => ({ value: c.id, label: c.label, hint: c.hint })),
              { value: "custom", label: "Your own text", hint: "Paste anything — code, lyrics, a novel chapter" },
            ]}
          />
          {custom && (
            <>
              <textarea className="tl-textarea" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Paste at least a few hundred characters…" spellCheck={false} />
              <button className="btn sm" disabled={draft.length < 100 || draft === config.customText} onClick={() => set({ customText: draft }, true)}>
                Train on this text
              </button>
            </>
          )}
          {!!vocab.length && (
            <div className="tl-vocab">
              <span className="muted">
                {vocab.length} tokens · {trainTokens.toLocaleString()} training chars
              </span>
              <div>
                {vocab.map((c) => (
                  <span key={c} style={{ color: charClass(c) }}>
                    {show(c)}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </Panel>
      <Panel title="Architecture" icon={<Boxes size={13} />}>
        <div className="stack">
          <div className="field">
            <span className="field-label">Layers</span>
            <Segmented value={config.layers} onChange={(v) => set({ layers: v }, true)} options={[1, 2, 3, 4].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <div className="field">
            <span className="field-label">Attention heads</span>
            <Segmented value={config.heads} onChange={(v) => set({ heads: v }, true)} options={[1, 2, 4].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <div className="field">
            <span className="field-label">Embedding size</span>
            <Segmented value={config.dim} onChange={(v) => set({ dim: v }, true)} options={[16, 24, 32, 48, 64].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <div className="field">
            <span className="field-label">Context length</span>
            <Segmented value={config.context} onChange={(v) => set({ context: v }, true)} options={[16, 24, 32, 48, 64].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <Slider label="Dropout" value={config.dropout} min={0} max={0.3} step={0.05} onChange={(v) => set({ dropout: v }, true)} />
        </div>
      </Panel>
      <Panel title="Optimization">
        <div className="stack">
          <Slider label="Peak learning rate" value={config.lr} min={1e-4} max={0.03} log onChange={(v) => set({ lr: v }, false)} hint="AdamW with gradient clipping at norm 1" />
          <Select label="Schedule" value={config.schedule} onChange={(v) => set({ schedule: v }, false)} options={schedules.list().map((s) => ({ value: s.id, label: s.label }))} />
          <Slider label="Training steps" value={config.steps} min={200} max={20000} step={100} onChange={(v) => set({ steps: Math.round(v / 100) * 100 }, false)} format={(v) => String(Math.round(v))} />
          <div className="field">
            <span className="field-label">Batch size</span>
            <Segmented value={config.batch} onChange={(v) => set({ batch: v }, false)} options={[4, 8, 12, 16, 32].map((v) => ({ value: v, label: String(v) }))} />
          </div>
        </div>
      </Panel>
    </aside>
  );
}

function LossPanel() {
  const { steps, loss, valSteps, valLoss } = useTL();
  const series = useMemo(
    () => [
      { id: "train", label: "Train", color: "#a78bfa", xs: steps, ys: loss, width: 1.6 },
      { id: "val", label: "Validation", color: "#22d3ee", xs: valSteps, ys: valLoss, width: 2 },
    ],
    [steps, loss, valSteps, valLoss],
  );
  return (
    <Panel title="Loss" className="tl-loss" bodyClass="fill-body" actions={<Legend items={[{ label: "Train", color: "#a78bfa" }, { label: "Validation", color: "#22d3ee" }]} />}>
      <LineChart series={series} xLabel="step" />
    </Panel>
  );
}

function SamplesPanel() {
  const samples = useTL((s) => s.samples);
  return (
    <Panel title="Live samples" icon={<Sparkles size={13} />} className="tl-samples" bodyClass="tl-samples-body">
      {samples.length === 0 && <div className="empty-note">Samples appear here as the model trains.</div>}
      {samples.map((s, i) => (
        <div key={`${s.step}-${i}`} className={`tl-sample ${i === 0 ? "latest" : ""}`}>
          <span className="tl-sample-step mono">step {s.step}</span>
          <pre>{s.text}</pre>
        </div>
      ))}
    </Panel>
  );
}

/* ------------------------------------------------------------------ */
/* Attention                                                           */
/* ------------------------------------------------------------------ */

function HeadThumb({ data, T, onClick, active, label }: { data: Float32Array; T: number; onClick: () => void; active: boolean; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current!;
    c.width = T;
    c.height = T;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(T, T);
    const rgb: [number, number, number] = [0, 0, 0];
    for (let i = 0; i < T * T; i += 1) {
      const r = Math.floor(i / T);
      const col = i % T;
      if (col > r) {
        img.data.set([10, 13, 20, 255], i * 4);
        continue;
      }
      sequential(Math.sqrt(data[i]), rgb);
      img.data.set([rgb[0], rgb[1], rgb[2], 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [data, T]);
  return (
    <button className={`head-thumb ${active ? "on" : ""}`} onClick={onClick} {...tipProps(label)}>
      <canvas ref={ref} />
    </button>
  );
}

function AttentionDetail({ data, tokens }: { data: Float32Array; tokens: string[] }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  const { selectedPos, setUi } = useTL();
  const T = tokens.length;
  const pad = 18;
  const cell = Math.max(4, Math.min((size.width - pad - 4) / T, (size.height - pad - 4) / T));
  useEffect(() => {
    const c = ref.current;
    if (!c || !size.width) return;
    const ctx = setupCanvas(c, size.width, size.height);
    const rgb: [number, number, number] = [0, 0, 0];
    ctx.font = `${Math.min(12, cell * 0.8)}px 'JetBrains Mono Variable', monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let r = 0; r < T; r += 1) {
      ctx.fillStyle = r === selectedPos ? "#e6e9f2" : "#6b7489";
      ctx.fillText(show(tokens[r]), pad / 2, pad + r * cell + cell / 2);
      ctx.fillStyle = "#6b7489";
      ctx.fillText(show(tokens[r]), pad + r * cell + cell / 2, pad / 2);
      for (let col = 0; col <= r; col += 1) {
        sequential(Math.sqrt(data[r * T + col]), rgb);
        ctx.fillStyle = `rgb(${rgb[0] | 0},${rgb[1] | 0},${rgb[2] | 0})`;
        ctx.fillRect(pad + col * cell, pad + r * cell, cell - (cell > 8 ? 1 : 0), cell - (cell > 8 ? 1 : 0));
      }
    }
    if (selectedPos !== null && selectedPos < T) {
      ctx.strokeStyle = "#e6e9f2";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(pad - 1, pad + selectedPos * cell - 1, (selectedPos + 1) * cell + 1, cell + 1);
    }
  }, [data, tokens, size, cell, T, selectedPos]);
  const cellAt = (e: React.MouseEvent) => {
    const rect = ref.current!.getBoundingClientRect();
    const col = Math.floor((e.clientX - rect.left - pad) / cell);
    const row = Math.floor((e.clientY - rect.top - pad) / cell);
    return row >= 0 && row < T && col >= 0 && col <= row ? { row, col } : null;
  };
  return (
    <div ref={wrap} className="att-detail">
      <canvas
        ref={ref}
        className="chart-canvas"
        onPointerMove={(e) => {
          const c = cellAt(e);
          if (!c) return useTip.getState().hide();
          useTip.getState().show(e.clientX, e.clientY, (
            <span className="mono">
              “{show(tokens[c.row])}” attends to “{show(tokens[c.col])}” · {(data[c.row * T + c.col] * 100).toFixed(1)}%
            </span>
          ));
        }}
        onPointerLeave={() => useTip.getState().hide()}
        onClick={(e) => {
          const c = cellAt(e);
          if (c) setUi({ selectedPos: c.row });
        }}
      />
    </div>
  );
}

function NextToken() {
  const { probe, selectedPos } = useTL();
  if (!probe) return <div className="empty-note">—</div>;
  const T = probe.tokens.length;
  const pos = selectedPos !== null && selectedPos < T ? selectedPos : T - 1;
  const V = probe.vocab.length;
  const row = probe.probs.subarray(pos * V, pos * V + V);
  const top = Array.from(row, (p, i) => ({ p, c: probe.vocab[i] }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 8);
  const context = probe.tokens.slice(Math.max(0, pos - 14), pos + 1).join("");
  return (
    <div className="next-token">
      <div className="next-context mono">
        …{[...context].map((c, i) => (
          <span key={i} className={c === "\n" || c === " " ? "ws" : ""}>
            {show(c)}
          </span>
        ))}
        <span className="cursor">▍</span>
      </div>
      {top.map(({ p, c }) => (
        <div key={c} className="next-row">
          <span className="next-char mono" style={{ color: charClass(c) }}>
            {show(c)}
          </span>
          <span className="next-bar">
            <span style={{ width: `${p * 100}%`, background: charClass(c) }} />
          </span>
          <span className="mono next-p">{(p * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}

function EmbeddingMap() {
  const probe = useTL((s) => s.probe);
  const [wrap, size] = useSize<HTMLDivElement>();
  if (!probe) return <div ref={wrap} className="emb-map" />;
  const V = probe.vocab.length;
  // Scale each axis by a robust spread so a few outliers don't squash the cloud.
  const spread = [0, 1].map((a) => {
    const center = Array.from({ length: V }, (_, i) => probe.embedding[i * 2 + a]).sort((x, y) => x - y)[V >> 1];
    const dev = Array.from({ length: V }, (_, i) => Math.abs(probe.embedding[i * 2 + a] - center)).sort((x, y) => x - y);
    return { center, scale: dev[Math.floor(V * 0.85)] * 1.15 || 1 };
  });
  const pad = 16;
  const clamp = (v: number) => Math.max(-1, Math.min(1, v));
  return (
    <div ref={wrap} className="emb-map">
      {probe.vocab.map((c, i) => {
        const x = size.width / 2 + clamp((probe.embedding[i * 2] - spread[0].center) / spread[0].scale) * (size.width / 2 - pad);
        const y = size.height / 2 + clamp((probe.embedding[i * 2 + 1] - spread[1].center) / spread[1].scale) * (size.height / 2 - pad);
        return (
          <span key={c} className="emb-token mono" style={{ transform: `translate(${x}px, ${y}px) translate(-50%, -50%)`, color: charClass(c) }}>
            {show(c)}
          </span>
        );
      })}
    </div>
  );
}

function AttentionPanel() {
  const { probe, prompt, setUi, selectedLayer, selectedHead, config, temperature, continuation, generating, status } = useTL();
  const debounce = useRef<ReturnType<typeof setTimeout>>(undefined);
  const T = probe?.tokens.length ?? 0;
  const H = probe?.heads ?? config.heads;
  const head = (l: number, h: number) => probe!.attention[l].subarray(h * T * T, (h + 1) * T * T);
  const layer = Math.min(selectedLayer, (probe?.attention.length ?? 1) - 1);
  const compact = useCompact();
  return (
    <Panel title="Attention" icon={<TextCursorInput size={13} />} className="tl-attn" bodyClass="tl-attn-body">
      <div className="prompt-row">
        <input
          className="prompt-input mono"
          value={prompt}
          spellCheck={false}
          onChange={(e) => {
            setUi({ prompt: e.target.value, selectedPos: null });
            clearTimeout(debounce.current);
            debounce.current = setTimeout(() => client.probe(e.target.value), 120);
          }}
          placeholder="Type a prompt…"
        />
        <div className="prompt-temp">
          <Slider label="Temperature" value={temperature} min={0.1} max={2} step={0.05} onChange={(v) => setUi({ temperature: v })} />
        </div>
        <button className="btn primary sm" disabled={generating || status === "loading" || status === "error"} onClick={() => client.generate()} {...tipProps(<TipLabel label="Sample a continuation" keys="g" />)}>
          <Sparkles size={13} /> Continue
        </button>
      </div>
      {continuation && (
        <div className="continuation mono">
          <span className="muted">{prompt}</span>
          <span className="cont-new">{continuation}</span>
        </div>
      )}
      {probe && T > 0 && (
        <div className="attn-layout">
          <div className="attn-grid" style={{ gridTemplateColumns: `auto repeat(${H}, minmax(0, 1fr))` }}>
            <span />
            {Array.from({ length: H }, (_, h) => (
              <span key={h} className="attn-axis">
                head {h + 1}
              </span>
            ))}
            {probe.attention.map((_, l) => (
              <div key={l} style={{ display: "contents" }}>
                <span className="attn-axis">L{l + 1}</span>
                {Array.from({ length: H }, (_, h) => (
                  <HeadThumb key={h} data={head(l, h)} T={T} active={l === layer && h === selectedHead} onClick={() => setUi({ selectedLayer: l, selectedHead: h })} label={`Layer ${l + 1} · head ${h + 1}`} />
                ))}
              </div>
            ))}
          </div>
          <div className="attn-main">
            <div className="attn-caption muted">
              Layer {layer + 1} · head {selectedHead + 1} · {compact ? "tap" : "click"} a row to inspect it
            </div>
            <AttentionDetail data={head(layer, Math.min(selectedHead, H - 1))} tokens={probe.tokens} />
          </div>
          <div className="attn-side">
            <div className="attn-caption muted">Next-token prediction</div>
            <NextToken />
          </div>
        </div>
      )}
    </Panel>
  );
}

export default function TransformerLab() {
  useEffect(() => {
    client.start();
    return () => client.stop();
  }, []);
  const compact = useCompact();
  const embedding = (
    <Panel title="Embedding space · PCA" className="tl-emb" bodyClass="fill-body">
      <EmbeddingMap />
    </Panel>
  );
  if (compact) {
    return (
      <CompactPage
        page="transformer"
        className="tl-compact"
        toolbar={<Toolbar />}
        sections={[
          { id: "train", label: "Train", icon: TrendingDown, render: () => (<><LossPanel /><SamplesPanel /></>) },
          { id: "attention", label: "Attention", icon: TextCursorInput, scroll: true, render: () => <AttentionPanel /> },
          { id: "embeddings", label: "Embeddings", icon: Orbit, render: () => embedding },
          { id: "setup", label: "Setup", icon: Settings2, render: () => <ConfigPanel /> },
        ]}
      />
    );
  }
  return (
    <div className="tl">
      <Toolbar />
      <ConfigPanel />
      <LossPanel />
      <SamplesPanel />
      {embedding}
      <AttentionPanel />
    </div>
  );
}
