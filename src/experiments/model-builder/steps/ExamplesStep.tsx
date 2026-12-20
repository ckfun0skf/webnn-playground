import { useMemo, useRef } from "react";
import { AlertTriangle, CheckCircle2, Download, FileUp } from "lucide-react";
import { toCsv } from "../../../data/csv";
import { distinctValues, kindOf, validate, type DataTable } from "../../../data/table";
import { useBuilder } from "../store";
import { DataGrid } from "../DataGrid";
import { ImportDialog, useCsvImport } from "../ImportDialog";
import { SaveButton } from "../../../library/SaveButton";
import { datasetAsset } from "../library";

export function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const fileSafe = (name: string) =>
  name
    .replace(/[^\w\- ]+/g, "")
    .trim()
    .replace(/\s+/g, "-")
    .toLowerCase() || "examples";

/** One plain sentence describing what the network will learn. */
export function describeTask(table: DataTable): string | null {
  const outs = table.columns.flatMap((c, j) => (c.role === "output" ? [j] : []));
  const ins = table.columns.filter((c) => c.role === "input").map((c) => c.name);
  if (!outs.length || !ins.length) return null;
  const from = ins.length > 3 ? `${ins.length} inputs` : ins.join(", ");
  if (outs.length === 1 && kindOf(table, outs[0]) === "category") {
    const values = distinctValues(table, outs[0]);
    const list = values.length > 5 ? `${values.length} possible answers` : values.join(" / ");
    return `Pick ${table.columns[outs[0]].name}: ${list} — from ${from}.`;
  }
  return `Predict ${outs.map((j) => table.columns[j].name).join(" and ")} as a number — from ${from}.`;
}

export function ExamplesStep() {
  const table = useBuilder((s) => s.table)!;
  const name = useBuilder((s) => s.name);
  const updateTable = useBuilder((s) => s.updateTable);
  const loadTable = useBuilder((s) => s.loadTable);
  const file = useRef<HTMLInputElement>(null);
  const csv = useCsvImport((t, n) => loadTable(n, t));
  const issues = useMemo(() => validate(table), [table]);
  const task = describeTask(table);

  return (
    <div className="examples">
      <div className="examples-bar">
        {task && (
          <span className="task-line">
            <CheckCircle2 size={15} />
            {task}
          </span>
        )}
        <div className="spacer" />
        <div className="examples-actions">
          <button className="btn sm" onClick={() => file.current?.click()}>
            <FileUp size={14} />
            Import CSV
          </button>
          <button className="btn sm" onClick={() => download(`${fileSafe(name)}.csv`, toCsv([table.columns.map((c) => c.name), ...table.rows]), "text/csv")}>
            <Download size={14} />
            Export CSV
          </button>
          <SaveButton key={`${table.rows.length}-${table.columns.length}`} label="Save" tip="Save these examples to your library" make={() => datasetAsset(name, table)} />
        </div>
      </div>
      {(issues.length > 0 || csv.error) && (
        <ul className="issues">
          {csv.error && (
            <li className="error">
              <AlertTriangle size={14} />
              {csv.error}
            </li>
          )}
          {issues.map((i) => (
            <li key={i.message} className={i.level}>
              <AlertTriangle size={14} />
              {i.message}
            </li>
          ))}
        </ul>
      )}
      <DataGrid table={table} onChange={updateTable} />
      <input ref={file} type="file" accept=".csv,.tsv,.txt,text/csv" hidden onChange={csv.onFile} />
      {csv.pending && <ImportDialog {...csv.pending} onCancel={csv.cancel} onImport={csv.confirm} />}
    </div>
  );
}
