import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AlertTriangle, FilePlus2, FileUp, Table2, X } from "lucide-react";
import { hasErrors, validate, type DataTable } from "../../data/table";
import { loadAsset, useLibrary } from "../../library/store";
import { resolveSource, sourceOptions } from "../../workflow/sources";
import { DataGrid } from "../model-builder/DataGrid";
import { ImportDialog, useCsvImport } from "../model-builder/ImportDialog";
import { datasetAsset } from "../model-builder/library";
import "../model-builder/builder.css";
import { useLab } from "./store";

const blank = (): DataTable => ({
  columns: [
    { name: "input 1", role: "input" },
    { name: "input 2", role: "input" },
    { name: "answer", role: "output" },
  ],
  rows: Array.from({ length: 4 }, () => ["", "", ""]),
});

/**
 * Your own examples: a spreadsheet to type or paste into, or a CSV file. They are saved in the
 * Library, so other tools can use them too; built-in tables are never changed, only copied.
 */
export default function TableDialog({ nodeId, prop, value, importing, onClose }: { nodeId: string; prop: string; value: string; importing: boolean; onClose: () => void }) {
  const [table, setTable] = useState<DataTable | null>(null);
  const [name, setName] = useState("My examples");
  /** The library table being edited, when it is one of yours. */
  const [mine, setMine] = useState<string | undefined>();
  const [changed, setChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);

  const start = (t: DataTable, n: string) => {
    setTable(t);
    setName(n);
    setMine(undefined);
    setChanged(true);
  };
  const csv = useCsvImport(start);

  useEffect(() => {
    let gone = false;
    void resolveSource("table", value, loadAsset).then((t) => {
      if (gone) return;
      const label = sourceOptions("table", useLibrary.getState().items).find((o) => o.value === value)?.label;
      const own = value.startsWith("library:") && !!t;
      setTable(structuredClone((t as DataTable) ?? blank()));
      setName(own && label ? label : label ? `My ${label.toLowerCase()}` : "My examples");
      setMine(own ? value.slice("library:".length) : undefined);
    });
    return () => void (gone = true);
  }, [value]);

  useEffect(() => {
    if (importing) file.current?.click();
  }, [importing]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => e.key === "Escape" && !csv.pending && onClose();
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [onClose, csv.pending]);

  const issues = useMemo(() => (table ? validate(table) : []), [table]);

  const use = async () => {
    if (!table) return;
    setBusy(true);
    try {
      // Rows left empty are spare lines, not examples.
      const kept = { ...table, rows: table.rows.filter((r) => r.some((c) => c.trim())) };
      const asset = datasetAsset(name.trim() || "My examples", kept);
      const meta = await useLibrary.getState().save(mine ? { ...asset, name: name.trim() || asset.name } : asset, mine);
      // Same id when it was yours already: setting it again rebuilds the workflow on the new rows.
      useLab.getState().setProp(nodeId, prop, `library:${meta.id}`);
      onClose();
    } catch (e) {
      setFailed(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return createPortal(
    <>
      <div className="modal-backdrop" onPointerDown={(e) => e.target === e.currentTarget && !changed && onClose()}>
        <div className="modal wf-table-dialog" role="dialog" aria-modal="true" aria-label="Examples">
          <header className="modal-head">
            <Table2 size={17} />
            <input className="input" value={name} onChange={(e) => setName(e.target.value)} aria-label="Name of these examples" />
            <div className="spacer" />
            <button className="btn sm" onClick={() => start(blank(), "My examples")}>
              <FilePlus2 size={14} />
              New
            </button>
            <button className="btn sm" onClick={() => file.current?.click()}>
              <FileUp size={14} />
              Import CSV
            </button>
            <button className="icon-btn" aria-label="Close" onClick={onClose}>
              <X size={16} />
            </button>
          </header>
          <div className="wf-table-grid">
            {table && (
              <DataGrid
                table={table}
                onChange={(f) => {
                  setChanged(true);
                  setTable((t) => (t ? f(t) : t));
                }}
              />
            )}
          </div>
          {(csv.error || failed || (changed && issues.length > 0)) && (
            <ul className="issues">
              {[csv.error, failed].map(
                (m) =>
                  m && (
                    <li key={m} className="error">
                      <AlertTriangle size={14} />
                      {m}
                    </li>
                  ),
              )}
              {changed &&
                issues.map((i) => (
                  <li key={i.message} className={i.level}>
                    <AlertTriangle size={14} />
                    {i.message}
                  </li>
                ))}
            </ul>
          )}
          <footer className="modal-foot">
            <button className="btn ghost" onClick={onClose}>
              Cancel
            </button>
            <button className="btn primary" onClick={use} disabled={busy || !changed || hasErrors(issues)}>
              Use these examples
            </button>
          </footer>
        </div>
      </div>
      <input ref={file} type="file" accept=".csv,.tsv,.txt,text/csv" hidden onChange={csv.onFile} />
      {csv.pending && <ImportDialog {...csv.pending} onCancel={csv.cancel} onImport={csv.confirm} />}
    </>,
    document.body,
  );
}
