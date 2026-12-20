import { useEffect, useState } from "react";
import { Eraser, Pause, Play, SkipForward } from "lucide-react";
import { Segmented, Slider, tipProps } from "../../../ui/controls";
import { gptClient, modelKey, useGpt } from "./store";
import { Inspector } from "./Inspector";
import { showToken, tokenHue } from "./TokenizerStep";

const LIMIT = 400;
const SPEEDS = [
  { value: 420, label: "Watch" },
  { value: 120, label: "Normal" },
  { value: 0, label: "Fast" },
];

export function RunStep() {
  const s = useGpt();
  const { run, setRun, vocab } = s;
  const [speed, setSpeed] = useState(120);
  const [layer, setLayer] = useState<number | "all">("all");
  const [prompt, setPrompt] = useState(run.prompt || s.text.slice(0, 24));
  const generated = run.traces.length;
  const ready = s.builtWith === modelKey(s) && s.progress.step > 0;

  // Streaming: ask for the next token each time the previous one arrives.
  useEffect(() => {
    if (!run.writing) return;
    if (generated >= LIMIT) {
      setRun({ writing: false });
      return;
    }
    const id = setTimeout(() => (generated === 0 ? gptClient.next(run.prompt) : gptClient.next()), generated === 0 ? 0 : speed);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.writing, generated]);

  const restart = (writing: boolean) => {
    useGpt.setState((x) => ({ run: { ...x.run, prompt, ids: [], promptLength: 0, traces: [], selected: null, writing } }));
    if (!writing) gptClient.next(prompt);
  };

  const togglePlay = () => {
    if (run.writing) return setRun({ writing: false });
    if (!generated || prompt !== run.prompt) restart(true);
    else setRun({ writing: true });
  };

  const step = () => {
    if (run.writing) setRun({ writing: false });
    if (!generated || prompt !== run.prompt) restart(false);
    else gptClient.next();
  };

  const selected = run.selected !== null ? run.traces[run.selected] : null;

  if (!ready) return <div className="empty-note tall">Train the network first.</div>;

  return (
    <div className="gpt-run">
      <div className="run-controls">
        <input className="text-input run-prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="Start the text…" aria-label="Prompt" data-tour="gpt-prompt" />
        <button className={`play-btn ${run.writing ? "running" : ""}`} onClick={togglePlay} aria-label={run.writing ? "Pause" : "Write"} data-tour="gpt-write" {...tipProps(run.writing ? "Pause" : "Write")}>
          {run.writing ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
        </button>
        <button className="icon-btn" onClick={step} aria-label="One token" data-tour="gpt-step" {...tipProps("Write one token")}>
          <SkipForward size={16} />
        </button>
        <button className="icon-btn" onClick={() => setRun({ ids: [], promptLength: 0, traces: [], selected: null, writing: false })} disabled={!generated} aria-label="Clear" {...tipProps("Clear")}>
          <Eraser size={16} />
        </button>
      </div>
      <div className="run-settings">
        <Slider label="Temperature" value={run.temperature} min={0.1} max={2} step={0.05} onChange={(v) => setRun({ temperature: v })} hint="Low: always the likeliest token, repetitive. High: more surprising, more mistakes." />
        <div className="field">
          <span className="field-label">Speed</span>
          <Segmented value={speed} onChange={setSpeed} options={SPEEDS} />
        </div>
      </div>

      <div className="run-layout">
        <div className="panel run-output" data-tour="gpt-output">
          <header className="panel-head">
            <div className="panel-title">Text</div>
            <div className="spacer" />
            <span className="muted small">{generated ? "Tap a token to look inside" : ""}</span>
          </header>
          <div className="panel-body">
            {!run.ids.length ? (
              <div className="empty-note">Press play to let it write, or step one token at a time.</div>
            ) : (
              <div className="token-flow run-text">
                {run.ids.map((id, i) => {
                  const g = i - run.promptLength;
                  const t = vocab[id] ?? "";
                  if (g < 0)
                    return (
                      <span key={i} className={`tok prompt ${t === "\n" ? "nl" : ""}`}>
                        {showToken(t)}
                      </span>
                    );
                  const conf = run.traces[g]?.chosenP ?? 0;
                  return (
                    <button
                      key={i}
                      className={`tok gen ${run.selected === g ? "sel" : ""} ${t === "\n" ? "nl" : ""}`}
                      style={{ "--h": tokenHue(id), "--c": conf } as React.CSSProperties}
                      onClick={() => setRun({ selected: g, writing: false })}
                      {...tipProps(`${Math.round(conf * 100)}% likely`)}
                    >
                      {showToken(t)}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
        <div className="panel run-inspector" data-tour="gpt-inspector">
          <header className="panel-head">
            <div className="panel-title">Inside the network</div>
            <div className="spacer" />
            {selected && run.selected !== null && <span className="muted small">token {run.selected + 1}</span>}
          </header>
          <div className="panel-body">{selected ? <Inspector key={run.selected} trace={selected} layer={typeof layer === "number" && layer >= selected.attention.length ? "all" : layer} onLayer={setLayer} /> : <div className="empty-note">Each token it writes can be followed through every layer here.</div>}</div>
        </div>
      </div>
    </div>
  );
}
