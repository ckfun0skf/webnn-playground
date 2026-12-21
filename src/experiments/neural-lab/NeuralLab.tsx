import { useEffect, useRef, useState } from "react";
import { Activity, Brush, Eye, Grid2x2, Link2, Network, Pause, Play, RotateCcw, ScatterChart, Settings2, Share2, StepForward } from "lucide-react";
import { useCommands } from "../../app/commands";
import { CLASS_COLORS } from "../../ui/canvas";
import { formatNumber, Kbd, Panel, Segmented, Stat, TipLabel, tipProps, Toggle } from "../../ui/controls";
import { CompactPage, useCompact } from "../../ui/responsive";
import { LabSession } from "./engine";
import { Inspector } from "./Inspector";
import { LabGoal } from "./Goal";
import { NetworkView } from "./NetworkView";
import { OutputPlot } from "./OutputPlot";
import { runtime, useTick } from "./runtime";
import { SidePanel } from "./SidePanel";
import { describeConfig, encodeConfig, SPEEDS, useLab } from "./store";
import "./lab.css";

function archive(session: LabSession) {
  if (session.step < 2) return;
  const h = session.history;
  useLab.getState().addRun({
    label: describeConfig(session.config),
    config: session.config,
    steps: h.steps.slice(),
    trainLoss: h.trainLoss.slice(),
    testLoss: h.testLoss.slice(),
    finalTrain: h.trainLoss.at(-1) ?? NaN,
    finalTest: h.testLoss.at(-1) ?? NaN,
    finalAcc: (session.test.length ? h.testAcc.at(-1) : h.trainAcc.at(-1)) ?? NaN,
  });
}

/** Owns the session lifecycle and the animation loop. */
function useTrainingLoop() {
  const generation = useLab((s) => s.generation);

  // (Re)build the session on structural changes.
  useEffect(() => {
    if (runtime.session) archive(runtime.session);
    const session = new LabSession(useLab.getState().config);
    session.record();
    runtime.session = session;
    runtime.refresh();
  }, [generation]);

  // Apply live (non-structural) changes to the running session.
  useEffect(
    () =>
      useLab.subscribe((state, prev) => {
        const s = runtime.session;
        if (!s || state.generation !== prev.generation || state.config === prev.config) return;
        const c = state.config;
        if (c.optimizer !== prev.config.optimizer || c.hyper !== prev.config.hyper) s.setOptimizer(c.optimizer, c.hyper);
        if (c.loss !== prev.config.loss) s.config.loss = c.loss;
        s.setLive({ batchSize: c.batchSize, l1: c.l1, l2: c.l2, dropout: c.dropout });
        s.record();
        runtime.refresh();
      }),
    [],
  );

  // Animation loop.
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const st = useLab.getState();
      const s = runtime.session;
      if (s && st.running && s.train.length) {
        const start = performance.now();
        if (st.speed === 0) {
          while (performance.now() - start < 9) s.trainStep();
        } else for (let i = 0; i < st.speed; i += 1) s.trainStep();
        s.record();
        runtime.refresh();
        const last = s.history.trainLoss.at(-1);
        if (last !== undefined && !Number.isFinite(last)) useLab.getState().setUi({ running: false });
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  useEffect(
    () => () => {
      useLab.getState().setUi({ running: false });
    },
    [],
  );
}

function Toolbar() {
  useTick();
  const { running, speed, setUi, reset, config } = useLab();
  const s = runtime.session;
  const [copied, setCopied] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const h = s?.history;
  const trainLoss = h?.trainLoss.at(-1);
  const testLoss = h?.testLoss.at(-1);
  const acc = s?.test.length ? h?.testAcc.at(-1) : h?.trainAcc.at(-1);
  const diverged = trainLoss !== undefined && !Number.isFinite(trainLoss) && (s?.step ?? 0) > 0;

  const step = () => {
    if (!s || !s.train.length) return;
    s.trainStep();
    s.record();
    runtime.refresh();
  };
  const compact = useCompact();
  const share = async () => {
    const url = `${location.origin}${location.pathname}#/neural?c=${encodeConfig(config)}`;
    if (compact && navigator.share) {
      // Phones get the native share sheet; dismissing it is not an error worth reporting.
      await navigator.share({ title: "Neural Lab", text: describeConfig(config), url }).catch(() => undefined);
      return;
    }
    await navigator.clipboard.writeText(url);
    setCopied(true);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setCopied(false), 1600);
  };

  useCommands("neural-lab", [
    { id: "lab-play", label: running ? "Pause training" : "Start training", group: "Neural Lab", icon: running ? Pause : Play, keys: "space", run: () => setUi({ running: !useLab.getState().running }), enabled: !!s?.train.length },
    { id: "lab-step", label: "Train one step", group: "Neural Lab", icon: StepForward, keys: "right", run: step, enabled: !!s?.train.length },
    { id: "lab-reset", label: "Reset network", group: "Neural Lab", icon: RotateCcw, keys: "r", run: reset },
    { id: "lab-test", label: "Toggle test data", group: "Neural Lab", icon: Eye, keys: "t", run: () => setUi({ showTest: !useLab.getState().showTest }) },
    { id: "lab-discrete", label: "Toggle discrete output", group: "Neural Lab", icon: Grid2x2, keys: "d", run: () => setUi({ discretize: !useLab.getState().discretize }) },
    { id: "lab-share", label: "Copy shareable link", group: "Neural Lab", icon: Link2, run: share },
  ]);

  return (
    <div className={`${compact ? "compact-toolbar" : "lab-toolbar"} panel`}>
      <div className="lab-transport">
        <button className="icon-btn" onClick={reset} {...tipProps(<TipLabel label="Reset" keys="r" />)}>
          <RotateCcw size={17} />
        </button>
        <button className={`play-btn ${running ? "running" : ""}`} data-tour="lab-play" disabled={!s?.train.length} onClick={() => setUi({ running: !running })} {...tipProps(<TipLabel label={running ? "Pause" : "Train"} keys="space" />)}>
          {running ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
        </button>
        <button className="icon-btn wide-only" disabled={!s?.train.length} onClick={step} {...tipProps(<TipLabel label="Single step" keys="right" />)}>
          <StepForward size={17} />
        </button>
      </div>
      <div className="lab-counters">
        <Stat label="Epoch" value={String(s?.epoch ?? 0).padStart(4, "0")} />
        <span className="wide-only">
          <Stat label="Step" value={String(s?.step ?? 0).padStart(5, "0")} />
        </span>
      </div>
      <Segmented className="wide-only" value={speed} onChange={(v) => setUi({ speed: v })} options={SPEEDS.map((sp) => ({ ...sp, tip: sp.value ? `${sp.value} steps per frame` : "As many steps as fit in each frame" }))} />
      <div className="spacer" />
      {diverged ? (
        <span className="chip" style={{ color: "var(--bad)", borderColor: "rgba(251,113,133,0.4)" }}>
          {compact ? "Diverged" : "Diverged — lower the learning rate and reset"}
        </span>
      ) : (
        <div className="lab-metrics">
          <Stat label="Train loss" value={trainLoss !== undefined && Number.isFinite(trainLoss) ? formatNumber(trainLoss) : "—"} />
          {!!s?.test.length && !compact && <Stat label="Test loss" value={testLoss !== undefined && Number.isFinite(testLoss) ? formatNumber(testLoss) : "—"} />}
          {s?.task === "classification" && <Stat label={s.test.length ? "Test acc" : "Accuracy"} value={acc !== undefined && Number.isFinite(acc) ? `${(acc * 100).toFixed(1)}%` : "—"} color="var(--good)" />}
          {!compact && <Stat label="Params" value={s?.model.parameterCount() ?? 0} />}
        </div>
      )}
      {compact ? (
        <button className="icon-btn" aria-label="Share" onClick={share}>
          <Share2 size={17} />
        </button>
      ) : (
        <button className="btn sm" onClick={share} {...tipProps("Copy a link that recreates this exact setup")}>
          <Link2 size={13} />
          {copied ? "Copied" : "Share"}
        </button>
      )}
    </div>
  );
}

function OutputPanel() {
  useTick();
  const { showTest, discretize, painting, paintClass, setUi } = useLab();
  const s = runtime.session;
  const canPaint = s?.task === "classification";
  return (
    <Panel
      title="Output"
      tour="lab-output"
      className="lab-output"
      bodyClass="lab-output-body"
      actions={
        canPaint ? (
          <button className={`icon-btn sm ${painting ? "active" : ""}`} onClick={() => setUi({ painting: !painting })} {...tipProps("Paint points onto the plane")}>
            <Brush size={14} />
          </button>
        ) : undefined
      }
    >
      <OutputPlot />
      {canPaint && painting && (
        <div className="paint-bar">
          {Array.from({ length: s!.classes }, (_, k) => (
            <button key={k} className={`swatch ${paintClass === k ? "on" : ""}`} style={{ background: CLASS_COLORS[k] }} onClick={() => setUi({ paintClass: k })} {...tipProps(`Class ${k + 1}`)} />
          ))}
          <span className="muted">Click the plane to add points</span>
        </div>
      )}
      <div className="output-toggles">
        {!!s?.test.length && <div data-tour="lab-show-test"><Toggle label={<span>Show test data <Kbd keys="t" /></span>} value={showTest} onChange={(v) => setUi({ showTest: v })} /></div>}
        <Toggle label={<span>Discrete output <Kbd keys="d" /></span>} value={discretize} onChange={(v) => setUi({ discretize: v })} />
      </div>
    </Panel>
  );
}

function NetworkPanel() {
  return (
    <section className="panel lab-network" data-tour="lab-network">
      <LabGoal />
      <div className="netview-area">
        <NetworkView />
      </div>
    </section>
  );
}

export default function NeuralLab() {
  useTrainingLoop();
  const compact = useCompact();
  if (compact) {
    return (
      <CompactPage
        page="lab"
        toolbar={<Toolbar />}
        sections={[
          { id: "network", label: "Network", icon: Network, render: () => <NetworkPanel /> },
          { id: "output", label: "Output", icon: ScatterChart, render: () => <OutputPanel /> },
          { id: "metrics", label: "Metrics", icon: Activity, render: () => <Inspector /> },
          { id: "setup", label: "Setup", icon: Settings2, render: () => <SidePanel /> },
        ]}
      />
    );
  }
  return (
    <div className="lab">
      <Toolbar />
      <SidePanel />
      <NetworkPanel />
      <Inspector />
      <OutputPanel />
    </div>
  );
}
