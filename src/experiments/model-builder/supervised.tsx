import { useEffect, useRef } from "react";
import { Code2, Database, FileUp, Network, Play, Table2, Wand2 } from "lucide-react";
import { useGenerator } from "./GeneratorDialog";
import { LibraryPicks } from "./LibraryPicks";
import { hasErrors, validate } from "../../data/table";
import { reachable, useBuilder } from "./store";
import { blankTable, samples } from "../../data/samples";
import { ImportDialog, useCsvImport } from "./ImportDialog";
import { ExamplesStep } from "./steps/ExamplesStep";
import { NetworkStep } from "./steps/NetworkStep";
import { TrainStep } from "./steps/TrainStep";
import { UseStep } from "./steps/UseStep";
import type { Flow, FlowStep } from "./methods";

/* Supervised learning: a table of examples → a dense network → predictions. */

const STEPS: FlowStep[] = [
  {
    id: "examples",
    label: "Examples",
    icon: Database,
    title: "Show it examples",
    next: "Design the network",
    guide: (
      <>
        <p>
          Each row is one example. <b className="role-in">Input</b> columns are what the network gets to see; the <b className="role-out">output</b> column is the answer it should learn to give.
        </p>
        <p>More examples, and more varied ones, make a smarter network. Paste straight from a spreadsheet, or import a CSV.</p>
      </>
    ),
    render: () => <ExamplesStep />,
  },
  {
    id: "network",
    label: "Network",
    icon: Network,
    title: "Design the network",
    next: "Train it",
    guide: (
      <>
        <p>
          Inputs flow left to right through <b>hidden layers</b> of neurons. Each neuron mixes the numbers it receives and passes on the result.
        </p>
        <p>More neurons can learn more complicated patterns, but need more examples and can start memorizing. The recommended size suits your data.</p>
      </>
    ),
    render: () => <NetworkStep />,
  },
  {
    id: "train",
    label: "Train",
    icon: Play,
    title: "Train it",
    next: "Use it",
    guide: (
      <>
        <p>Training shows the network your examples again and again, nudging every connection to shrink its error a little each time.</p>
        <p>
          Some examples are <b>held back</b> and never trained on. How the network does on those tells you whether it really learned, or only memorized.
        </p>
      </>
    ),
    render: () => <TrainStep />,
  },
  {
    id: "use",
    label: "Use",
    icon: Wand2,
    title: "Use your network",
    guide: "Ask the trained network about new cases, check where it goes wrong, run it on a whole file, or download it.",
    render: () => <UseStep />,
  },
];

/** Trains in small time slices each frame, wherever the wizard is. */
function useTrainingLoop() {
  const running = useBuilder((s) => s.running);
  useEffect(() => {
    if (!running) return;
    let raf = 0;
    const frame = () => {
      const s = useBuilder.getState();
      const t = s.trainer ?? s.ensureTrainer();
      if (!t || t.epoch >= s.training.epochs) {
        s.setRunning(false);
        s.bump();
        return;
      }
      t.run(14, s.training.epochs);
      s.bump();
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [running]);
}

export function useSupervisedFlow(): Flow {
  const step = useBuilder((s) => s.step);
  const setStep = useBuilder((s) => s.setStep);
  const table = useBuilder((s) => s.table);
  const trainer = useBuilder((s) => s.trainer);
  useBuilder((s) => s.tick);
  useTrainingLoop();
  const open = reachable({ table, trainer });
  const index = STEPS.findIndex((s) => s.id === step);
  const next = STEPS[index + 1];
  const issues = table ? validate(table) : [];
  const blocker = next && !open[next.id as keyof typeof open] ? (step === "train" ? "Train for a moment first." : hasErrors(issues) ? issues.find((i) => i.level === "error")!.message : null) : null;
  return { steps: STEPS, step, setStep: (id) => setStep(id as typeof step), open, blocker };
}

/** Starting points for a table of examples. */
export function SupervisedSources() {
  const table = useBuilder((s) => s.table);
  const name = useBuilder((s) => s.name);
  const loadTable = useBuilder((s) => s.loadTable);
  const setStep = useBuilder((s) => s.setStep);
  const file = useRef<HTMLInputElement>(null);
  const csv = useCsvImport((t, n) => loadTable(n, t));
  return (
    <>
      <div className="source-grid">
        {table && (
          <button className="source-card resume" onClick={() => setStep("examples")}>
            <Table2 size={18} />
            <b>Continue with {name || "your table"}</b>
            <span>{table.rows.length} examples</span>
          </button>
        )}
        {samples.map((s) => (
          <button key={s.id} data-tour={`builder-sample-${s.id}`} className="source-card" onClick={() => loadTable(s.label, s.build())}>
            <span className={`source-kind ${s.kind}`}>{s.kind === "category" ? "Pick a kind" : "Predict a number"}</span>
            <b>{s.label}</b>
            <span>{s.question}</span>
          </button>
        ))}
        <button className="source-card" onClick={() => file.current?.click()}>
          <FileUp size={18} />
          <b>Import a CSV file</b>
          <span>From a spreadsheet: one row per example, one column per value.</span>
        </button>
        <button className="source-card" data-tour="builder-code" onClick={() => useGenerator.getState().show()}>
          <Code2 size={18} />
          <b>Write code</b>
          <span>A function makes the examples — as many as you like.</span>
        </button>
        <button className="source-card" onClick={() => loadTable("My examples", blankTable())}>
          <Table2 size={18} />
          <b>Type them in</b>
          <span>Start from an empty table.</span>
        </button>
      </div>
      <LibraryPicks method="supervised" />
      {csv.error && <p className="issues-inline error">{csv.error}</p>}
      <input ref={file} type="file" accept=".csv,.tsv,.txt,text/csv" hidden onChange={csv.onFile} />
      {csv.pending && <ImportDialog {...csv.pending} onCancel={csv.cancel} onImport={csv.confirm} />}
    </>
  );
}
