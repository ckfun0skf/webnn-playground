import { useEffect, useMemo, useState } from "react";
import { Box, ChevronDown, ChevronRight, Map as MapIcon, Pause, Play, RotateCcw, StepForward, TrendingDown, Users } from "lucide-react";
import { useCommands } from "../../app/commands";
import { optimizers } from "../../core/optim";
import { formatNumber, HyperControls, Panel, Segmented, Select, Slider, Stat, TipLabel, tipProps } from "../../ui/controls";
import { LineChart, type Series } from "../../ui/LineChart";
import { CompactPage, useCompact } from "../../ui/responsive";
import { Contour } from "./Contour";
import { sampleSurface, surfaces } from "./functions";
import { arena, buildRace, useArena } from "./race";
import { Surface3D } from "./Surface3D";
import "./arena.css";

function useTicker(hz = 10) {
  const [, setT] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setT((t) => t + 1), 1000 / hz);
    return () => clearInterval(id);
  }, [hz]);
}

function useRaceLoop() {
  const generation = useArena((s) => s.generation);
  useEffect(() => {
    arena.race = buildRace();
    arena.emit();
  }, [generation]);
  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const s = useArena.getState();
      const race = arena.race;
      if (race && s.running) {
        for (let i = 0; i < s.speed; i += 1) race.advance(s.noise);
        if (race.finished) useArena.getState().setUi({ running: false });
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(raf);
      useArena.getState().setUi({ running: false });
    };
  }, []);
}

function RacerList() {
  useTicker(8);
  const { settings, setRacer } = useArena();
  const [open, setOpen] = useState<string | null>(null);
  const race = arena.race;
  const ranked = race ? [...race.racers].sort((a, b) => (a.diverged ? 1 : 0) - (b.diverged ? 1 : 0) || a.values[a.values.length - 1] - b.values[b.values.length - 1]) : [];
  const rank = new Map(ranked.map((r, i) => [r.id, i + 1]));
  return (
    <div className="racers">
      {optimizers.list().map((o) => {
        const st = settings[o.id];
        const r = race?.racers.find((x) => x.id === o.id);
        const value = r ? r.values[r.values.length - 1] : undefined;
        const others = Object.fromEntries(Object.entries(o.hyper).filter(([k]) => k !== "lr"));
        return (
          <div key={o.id} className={`racer ${st.enabled ? "on" : ""}`} style={{ "--racer": o.color } as React.CSSProperties}>
            <div className="racer-head">
              <button className="racer-check" onClick={() => setRacer(o.id, { enabled: !st.enabled })} {...tipProps(st.enabled ? "Remove from race" : "Add to race")}>
                <span />
              </button>
              <div className="racer-name">
                <b>{o.label}</b>
                <small>{o.update}</small>
              </div>
              {r && (
                <span className="racer-value mono">
                  {r.diverged ? <span style={{ color: "var(--bad)" }}>diverged</span> : <>#{rank.get(o.id)} · {formatNumber(value!)}</>}
                </span>
              )}
            </div>
            {st.enabled && (
              <div className="racer-body">
                <Slider label="Learning rate" value={Number(st.hyper.lr)} min={1e-5} max={3} log onChange={(v) => setRacer(o.id, { hyper: { ...st.hyper, lr: v } })} />
                {Object.keys(others).length > 0 && (
                  <>
                    <button className="racer-more" onClick={() => setOpen(open === o.id ? null : o.id)}>
                      {open === o.id ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                      {Object.values(others).map((p) => p.label).join(", ")}
                    </button>
                    {open === o.id && <HyperControls schema={others} values={st.hyper} onChange={(k, v) => setRacer(o.id, { hyper: { ...st.hyper, [k]: v } })} />}
                  </>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function ValueChart({ min }: { min: number }) {
  useTicker(6);
  const race = arena.race;
  const series: Series[] = (race?.racers ?? []).map((r) => {
    const xs = new Float32Array(r.values.length);
    const ys = new Float32Array(r.values.length);
    for (let i = 0; i < r.values.length; i += 1) {
      xs[i] = i;
      ys[i] = Math.max(1e-10, r.values[i] - min);
    }
    return { id: r.id, label: r.label, color: r.color, xs, ys };
  });
  return <LineChart series={series} logY xLabel="step" />;
}

export default function OptimizerArena() {
  useRaceLoop();
  useTicker(8);
  const { surface: surfaceId, setSurface, running, setUi, restart, noise, speed, view } = useArena();
  const surface = surfaces.get(surfaceId);
  const grid = useMemo(() => sampleSurface(surface, 180), [surface]);
  const race = arena.race;
  const canRun = !!race && race.racers.length > 0 && !race.finished;

  const step = () => {
    arena.race?.advance(useArena.getState().noise);
  };

  useCommands("arena", [
    { id: "arena-play", label: running ? "Pause race" : "Start race", group: "Optimizer Arena", icon: running ? Pause : Play, keys: "space", run: () => setUi({ running: !useArena.getState().running }), enabled: canRun || running },
    { id: "arena-step", label: "Advance one step", group: "Optimizer Arena", icon: StepForward, keys: "right", run: step, enabled: canRun },
    { id: "arena-reset", label: "Restart race", group: "Optimizer Arena", icon: RotateCcw, keys: "r", run: restart },
    ...surfaces.list().map((s) => ({ id: `arena-surface-${s.id}`, label: `Landscape: ${s.label}`, group: "Optimizer Arena", run: () => setSurface(s.id) })),
  ]);

  const compact = useCompact();
  const transport = (
    <div className="lab-transport">
      <button className="icon-btn" onClick={restart} {...tipProps(<TipLabel label="Restart" keys="r" />)}>
        <RotateCcw size={17} />
      </button>
      <button className={`play-btn ${running ? "running" : ""}`} data-tour="arena-play" disabled={!canRun && !running} onClick={() => setUi({ running: !running })} {...tipProps(<TipLabel label={running ? "Pause" : "Race"} keys="space" />)}>
        {running ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
      </button>
      {!compact && (
        <button className="icon-btn" disabled={!canRun} onClick={step} {...tipProps(<TipLabel label="Single step" keys="right" />)}>
          <StepForward size={17} />
        </button>
      )}
    </div>
  );
  const surfaceSelect = (
    <Select value={surfaceId} onChange={setSurface} options={surfaces.list().map((s) => ({ value: s.id, label: s.label, hint: s.formula }))} />
  );
  const noiseSlider = (
    <Slider label="Gradient noise" value={noise} min={0} max={2} step={0.05} onChange={(v) => setUi({ noise: v })} hint="Adds Gaussian noise to each gradient, mimicking mini-batch SGD" />
  );
  const speedControl = (
    <Segmented value={speed} onChange={(v) => setUi({ speed: v })} options={[1, 2, 5, 20].map((v) => ({ value: v, label: `${v}×`, tip: `${v} steps per frame` }))} />
  );
  const stepStat = <Stat label="Step" value={String(race?.step ?? 0).padStart(4, "0")} />;
  const view3d = (
    <div className="panel arena-view" data-tour="arena-3d">
      <Surface3D surface={surface} grid={grid} autoRotate={!running} />
      <span className="view-hint">{compact ? "Drag to orbit · pinch to zoom" : "Drag to orbit · scroll to zoom"}</span>
    </div>
  );
  const view2d = (
    <div className="panel arena-view" data-tour="arena-contour">
      <Contour surface={surface} grid={grid} />
      <span className="arena-formula mono">f(x, y) = {surface.formula}</span>
      <span className="view-hint">{compact ? "Tap to set the start point" : "Click anywhere to set the start point"}</span>
    </div>
  );
  const chart = (
    <Panel title="f(θ) − f* over steps" tour="arena-progress" className="arena-chart" bodyClass="arena-chart-body">
      <ValueChart min={grid.min} />
    </Panel>
  );

  if (compact) {
    return (
      <CompactPage
        page="arena"
        toolbar={
          <div className="panel compact-toolbar">
            {transport}
            <div className="arena-compact-select">{surfaceSelect}</div>
            {stepStat}
          </div>
        }
        sections={[
          { id: "3d", label: "3D", icon: Box, render: () => view3d },
          { id: "contour", label: "Contour", icon: MapIcon, render: () => view2d },
          {
            id: "racers",
            label: "Racers",
            icon: Users,
            render: () => (
              <Panel title="Racers" tour="arena-racers" className="arena-side" bodyClass="arena-side-body">
                <div className="arena-compact-settings">
                  {noiseSlider}
                  <div className="field">
                    <span className="field-label">Speed</span>
                    {speedControl}
                  </div>
                </div>
                <RacerList />
              </Panel>
            ),
          },
          { id: "progress", label: "Progress", icon: TrendingDown, render: () => chart },
        ]}
      />
    );
  }

  return (
    <div className="arena">
      <div className="panel arena-toolbar">
        {transport}
        {stepStat}
        <div style={{ width: 230 }}>{surfaceSelect}</div>
        <div className="spacer" />
        <div style={{ width: 170 }}>{noiseSlider}</div>
        {speedControl}
        <Segmented
          value={view}
          onChange={(v) => setUi({ view: v })}
          options={[
            { value: "split", label: "Split" },
            { value: "3d", label: "3D" },
            { value: "2d", label: "2D" },
          ]}
        />
      </div>

      <Panel title="Racers" tour="arena-racers" className="arena-side" bodyClass="arena-side-body">
        <RacerList />
      </Panel>

      <section className={`arena-views view-${view}`}>
        {view !== "2d" && view3d}
        {view !== "3d" && view2d}
      </section>

      {chart}
    </div>
  );
}
