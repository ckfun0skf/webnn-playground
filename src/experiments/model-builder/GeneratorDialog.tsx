import { lazy, Suspense, useEffect, useState } from "react";
import { AlertTriangle, Code2, Play, X } from "lucide-react";
import { create } from "zustand";
import { generatorTemplates } from "../../data/generators";
import { runGenerator, tableToText, type Generated } from "../../data/generator";
import { SaveButton } from "../../library/SaveButton";
import { uniqueName } from "../../library/store";
import { Slider } from "../../ui/controls";
import { useWizard } from "./methods";
import { useBuilder } from "./store";
import { useGpt } from "./gpt/store";

const CodeEditor = lazy(() => import("../../ui/CodeEditor"));

/** Open state, so any step (or the library) can open the code dialog. */
export const useGenerator = create<{ open: boolean; nonce: number; source: string | null; name: string; show(source?: string, name?: string): void; close(): void }>()((set) => ({
  open: false,
  nonce: 0,
  source: null,
  name: "",
  show: (source, name) => set((s) => ({ open: true, nonce: s.nonce + 1, source: source ?? null, name: name ?? "" })),
  close: () => set({ open: false }),
}));

/** Puts generated examples where the current method needs them. */
function use(result: Generated, name: string) {
  const method = useWizard.getState().method;
  if (result.kind === "text") {
    useWizard.getState().setMethod("language");
    useGpt.getState().setText(name, result.text);
    useGpt.getState().setStep("text");
  } else if (method === "language") {
    // For a language model, each example becomes a line: inputs → answer.
    useGpt.getState().setText(name, tableToText(result.table));
    useGpt.getState().setStep("text");
  } else {
    useBuilder.getState().loadTable(name, result.table);
  }
}

export function GeneratorDialog() {
  const open = useGenerator((s) => s.open);
  const nonce = useGenerator((s) => s.nonce);
  return open ? <GeneratorBody key={nonce} /> : null;
}

function GeneratorBody() {
  const { source: initial, name: initialName, close } = useGenerator();
  const method = useWizard((s) => s.method);
  const prefer = method === "language" ? "text" : "table";
  const first = generatorTemplates.list().find((t) => t.makes === prefer) ?? generatorTemplates.list()[0];
  const [template, setTemplate] = useState(initial ? "" : first.id);
  const [source, setSource] = useState(initial ?? first.source);
  const [count, setCount] = useState(first.count);
  const [result, setResult] = useState<Generated | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const name = initialName || (template ? generatorTemplates.get(template).label : "Examples from code");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && close();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [close]);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await runGenerator({ source, count, seed: 1 }));
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const goesTo = !result ? null : result.kind === "text" ? "Use this text" : method === "language" ? "Use as text, one line per example" : `Use ${result.table.rows.length} examples`;

  return (
    <div className="modal-backdrop" onPointerDown={(e) => e.target === e.currentTarget && close()}>
      <div className="modal generator" role="dialog" aria-modal="true" aria-label="Examples from code">
        <header className="modal-head">
          <Code2 size={17} />
          <b>Examples from code</b>
          <div className="spacer" />
          <button className="icon-btn" aria-label="Close" onClick={close}>
            <X size={16} />
          </button>
        </header>
        <div className="modal-body">
          <p className="import-help">
            Write a <code>generate()</code> function that returns examples (one object each; every key becomes a column) or a string of text. Start from one of these:
          </p>
          <div className="gen-templates">
            {generatorTemplates.list().map((t) => (
              <button
                key={t.id}
                className={`gen-template ${t.id === template ? "on" : ""}`}
                onClick={() => {
                  setTemplate(t.id);
                  setSource(t.source);
                  setCount(t.count);
                  setResult(null);
                  setError(null);
                }}
              >
                <b>{t.label}</b>
                <span>{t.hint}</span>
              </button>
            ))}
          </div>
          <div className="gen-editor">
            <Suspense fallback={<div className="empty-note">Loading editor…</div>}>
              <CodeEditor
                value={source}
                onChange={(v) => {
                  setSource(v);
                  setResult(null);
                }}
              />
            </Suspense>
          </div>
          <div className="gen-run">
            <Slider label="How many" value={count} min={10} max={20000} log onChange={(v) => setCount(Math.round(v))} format={(v) => Math.round(v).toLocaleString()} hint="Passed to generate() as count." />
            <button className="btn primary" onClick={run} disabled={busy} data-tour="gen-run">
              <Play size={14} />
              {busy ? "Running…" : "Run"}
            </button>
          </div>
          {error && (
            <ul className="issues">
              <li className="error">
                <AlertTriangle size={14} />
                {error}
              </li>
            </ul>
          )}
          {result?.kind === "table" && (
            <div className="import-preview">
              <table>
                <thead>
                  <tr>
                    {result.table.columns.map((c) => (
                      <th key={c.name} className={`role-${c.role}`}>
                        <div className="import-col-name">{c.name}</div>
                        <span className={`gen-role ${c.role}`}>{c.role === "output" ? "Answer" : "Input"}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.table.rows.slice(0, 5).map((r, i) => (
                    <tr key={i}>
                      {r.map((v, j) => (
                        <td key={j} className={`role-${result.table.columns[j].role}`}>
                          {v}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {result?.kind === "text" && <pre className="gen-text mono">{result.text.slice(0, 700)}</pre>}
        </div>
        <footer className="modal-foot">
          <SaveButton key={source} label="Save code" make={() => ({ kind: "code", name: uniqueName(name, "code"), summary: `Example generator · ${source.split("\n").length} lines`, origin: "design", role: "generator", body: { role: "generator", source } })} />
          <div className="spacer" />
          <button className="btn ghost" onClick={close}>
            Cancel
          </button>
          <button
            className="btn primary"
            disabled={!result}
            data-tour="gen-use"
            onClick={() => {
              if (!result) return;
              use(result, name);
              close();
            }}
          >
            {goesTo ?? "Run the code first"}
          </button>
        </footer>
      </div>
    </div>
  );
}
