import { useEffect, useMemo, useState, type ChangeEvent } from "react";
import { AlertTriangle, FileSpreadsheet, X } from "lucide-react";
import { looksLikeHeader, parseCsv } from "../../data/csv";
import { detectKind, hasErrors, validate, type DataTable, type Role } from "../../data/table";
import { Toggle } from "../../ui/controls";
import { RolePicker } from "./RolePicker";

interface Pending {
  fileName: string;
  rows: string[][];
}

/** Reads a chosen CSV file and holds it until the person confirms the columns. */
export function useCsvImport(onDone: (table: DataTable, name: string) => void) {
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState<string | null>(null);
  return {
    pending,
    error,
    onFile: async (e: ChangeEvent<HTMLInputElement>) => {
      const f = e.target.files?.[0];
      e.target.value = "";
      if (!f) return;
      const rows = parseCsv(await f.text());
      if (!rows.length) {
        setError(`“${f.name}” has no rows.`);
        return;
      }
      setError(null);
      setPending({ fileName: f.name, rows });
    },
    cancel: () => setPending(null),
    confirm: (table: DataTable, name: string) => {
      setPending(null);
      onDone(table, name);
    },
  };
}

/** Best first guess: the last column is the answer; ID-like text columns are skipped. */
function guessRoles(names: string[], body: string[][]): Role[] {
  const probe: DataTable = { columns: names.map((name) => ({ name, role: "input" })), rows: body };
  return names.map((_, j) => {
    if (j === names.length - 1) return "output";
    const values = new Set(body.map((r) => (r[j] ?? "").trim()));
    if (values.size <= 1) return "ignore";
    if (detectKind(probe, j) === "category" && values.size > Math.max(20, body.length * 0.5)) return "ignore";
    return "input";
  });
}

export function ImportDialog({ fileName, rows, onCancel, onImport }: Pending & { onCancel: () => void; onImport: (table: DataTable, name: string) => void }) {
  const width = Math.max(...rows.slice(0, 200).map((r) => r.length));
  const [header, setHeader] = useState(() => looksLikeHeader(rows));
  const names = useMemo(() => Array.from({ length: width }, (_, j) => (header ? (rows[0][j] ?? "").trim() : "") || `column ${j + 1}`), [header, rows, width]);
  const body = useMemo(() => (header ? rows.slice(1) : rows).map((r) => Array.from({ length: width }, (_, j) => r[j] ?? "")), [header, rows, width]);
  const [roles, setRoles] = useState<Role[]>(() => guessRoles(names, body));
  useEffect(() => setRoles(guessRoles(names, body)), [names, body]);

  const table: DataTable = useMemo(() => ({ columns: names.map((name, j) => ({ name, role: roles[j] ?? "input" })), rows: body }), [names, roles, body]);
  const issues = useMemo(() => validate(table), [table]);
  const datasetName = fileName.replace(/\.[^.]+$/, "");

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onCancel();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);

  return (
    <div className="modal-backdrop" onPointerDown={(e) => e.target === e.currentTarget && onCancel()}>
      <div className="modal import" role="dialog" aria-modal="true" aria-label="Import CSV">
        <header className="modal-head">
          <FileSpreadsheet size={17} />
          <b>{fileName}</b>
          <span className="muted">{body.length} rows</span>
          <div className="spacer" />
          <button className="icon-btn" aria-label="Close" onClick={onCancel}>
            <X size={16} />
          </button>
        </header>
        <div className="modal-body">
          <p className="import-help">
            Choose what each column is for: an <b className="role-in">input</b> the network sees, the <b className="role-out">output</b> it should predict, or <b>skip</b> it.
          </p>
          <Toggle label="First row has column names" value={header} onChange={setHeader} />
          <div className="import-preview">
            <table>
              <thead>
                <tr>
                  {names.map((n, j) => (
                    <th key={j} className={`role-${roles[j]}`}>
                      <div className="import-col-name">{n}</div>
                      <RolePicker value={roles[j] ?? "input"} onChange={(r) => setRoles((prev) => prev.map((v, k) => (k === j ? r : v)))} />
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {body.slice(0, 6).map((r, i) => (
                  <tr key={i}>
                    {r.map((c, j) => (
                      <td key={j} className={`role-${roles[j]}`}>
                        {c}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {issues.length > 0 && (
            <ul className="issues">
              {issues.map((i) => (
                <li key={i.message} className={i.level}>
                  <AlertTriangle size={14} />
                  {i.message}
                </li>
              ))}
            </ul>
          )}
        </div>
        <footer className="modal-foot">
          <button className="btn ghost" onClick={onCancel}>
            Cancel
          </button>
          <button className="btn primary" disabled={hasErrors(issues.filter((i) => !/Add some examples/.test(i.message))) || !body.length} onClick={() => onImport(table, datasetName)}>
            Import {body.length} examples
          </button>
        </footer>
      </div>
    </div>
  );
}
