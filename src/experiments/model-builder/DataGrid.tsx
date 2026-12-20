import { useEffect, useMemo, useRef, useState, type ClipboardEvent, type KeyboardEvent } from "react";
import { Hash, Plus, Trash2, Type, X } from "lucide-react";
import { parseCsv } from "../../data/csv";
import { distinctValues, kindOf, parseNumber, type DataTable, type Role } from "../../data/table";
import { tipProps } from "../../ui/controls";
import { RolePicker } from "./RolePicker";

const ROW_H = 34;
const OVERSCAN = 8;

const setCell = (t: DataTable, r: number, c: number, v: string): DataTable => {
  const rows = t.rows.slice();
  rows[r] = rows[r].slice();
  rows[r][c] = v;
  return { ...t, rows };
};

/**
 * Editable spreadsheet for examples. Rows are virtualized so imported files with thousands
 * of rows stay smooth; pasting a block copied from a spreadsheet fills cells from the caret.
 */
export function DataGrid({ table, onChange }: { table: DataTable; onChange: (fn: (t: DataTable) => DataTable) => void }) {
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, height: 600 });
  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setView({ top: el.scrollTop, height: el.clientHeight }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const kinds = useMemo(() => table.columns.map((_, j) => kindOf(table, j)), [table]);
  const counts = useMemo(() => table.columns.map((_, j) => (kinds[j] === "category" ? distinctValues(table, j).length : 0)), [table, kinds]);

  const first = Math.max(0, Math.floor(view.top / ROW_H) - OVERSCAN);
  const last = Math.min(table.rows.length, Math.ceil((view.top + view.height) / ROW_H) + OVERSCAN);

  const focusCell = (r: number, c: number) => {
    const el = scroller.current;
    if (!el) return;
    const top = r * ROW_H;
    if (top < el.scrollTop || top + ROW_H * 2 > el.scrollTop + el.clientHeight) el.scrollTop = top - el.clientHeight / 2;
    requestAnimationFrame(() => el.querySelector<HTMLInputElement>(`input[data-r="${r}"][data-c="${c}"]`)?.focus());
  };

  const addRow = () => {
    onChange((t) => ({ ...t, rows: [...t.rows, t.columns.map(() => "")] }));
    focusCell(table.rows.length, 0);
  };

  const onKey = (e: KeyboardEvent<HTMLInputElement>, r: number, c: number) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (r + 1 >= table.rows.length) addRow();
      focusCell(Math.min(r + 1, table.rows.length), c);
    } else if (e.key === "ArrowDown" && r + 1 < table.rows.length) {
      e.preventDefault();
      focusCell(r + 1, c);
    } else if (e.key === "ArrowUp" && r > 0) {
      e.preventDefault();
      focusCell(r - 1, c);
    }
  };

  const onPaste = (e: ClipboardEvent<HTMLInputElement>, r0: number, c0: number) => {
    const text = e.clipboardData.getData("text/plain");
    if (!/[\t\n]/.test(text.trim())) return;
    e.preventDefault();
    const block = parseCsv(text, text.includes("\t") ? "\t" : undefined);
    onChange((t) => {
      const width = Math.max(t.columns.length, c0 + Math.max(...block.map((b) => b.length)));
      const columns = [...t.columns, ...Array.from({ length: width - t.columns.length }, (_, k) => ({ name: `column ${t.columns.length + k + 1}`, role: "input" as Role }))];
      const rows = t.rows.map((row) => [...row, ...new Array<string>(width - row.length).fill("")]);
      block.forEach((cells, i) => {
        const r = r0 + i;
        if (r >= rows.length) rows.push(new Array<string>(width).fill(""));
        else rows[r] = rows[r].slice();
        cells.forEach((v, j) => (rows[r][c0 + j] = v.trim()));
      });
      return { columns, rows };
    });
  };

  const setColumn = (j: number, patch: Partial<DataTable["columns"][number]>) =>
    onChange((t) => {
      const columns = t.columns.map((c, k) => (k === j ? { ...c, ...patch } : c));
      // Only one category output makes sense: choosing a new output turns the others into inputs.
      if (patch.role === "output") columns.forEach((c, k) => k !== j && c.role === "output" && (kindOf(t, k) === "category" || kindOf(t, j) === "category") && (columns[k] = { ...c, role: "input" }));
      return { ...t, columns };
    });

  const removeColumn = (j: number) => onChange((t) => ({ columns: t.columns.filter((_, k) => k !== j), rows: t.rows.map((r) => r.filter((_, k) => k !== j)) }));
  const addColumn = () => onChange((t) => ({ columns: [...t.columns, { name: `column ${t.columns.length + 1}`, role: "input" }], rows: t.rows.map((r) => [...r, ""]) }));
  const removeRow = (r: number) => onChange((t) => ({ ...t, rows: t.rows.filter((_, k) => k !== r) }));

  const template = `44px repeat(${table.columns.length}, minmax(132px, 1fr)) 40px`;

  return (
    <div className="grid-wrap" data-tour="builder-grid">
      <div
        ref={scroller}
        className="grid-scroll"
        onScroll={(e) => setView({ top: e.currentTarget.scrollTop, height: e.currentTarget.clientHeight })}
      >
        <div className="grid" style={{ gridTemplateColumns: template, minWidth: 84 + table.columns.length * 132 }}>
          <div className="grid-head corner">#</div>
          {table.columns.map((col, j) => (
            <div key={j} className={`grid-head role-${col.role}`}>
              <div className="grid-head-row">
                <span className="kind-badge" {...tipProps(kinds[j] === "number" ? "Numbers" : `Text: ${counts[j]} different value${counts[j] === 1 ? "" : "s"}`, { tap: true })}>
                  {kinds[j] === "number" ? <Hash size={12} /> : <Type size={12} />}
                </span>
                <input className="grid-name" value={col.name} aria-label={`Column ${j + 1} name`} onChange={(e) => setColumn(j, { name: e.target.value })} />
                <button className="grid-x" aria-label={`Remove column ${col.name}`} onClick={() => removeColumn(j)} {...tipProps("Remove column")}>
                  <X size={13} />
                </button>
              </div>
              <RolePicker value={col.role} onChange={(role) => setColumn(j, { role })} />
            </div>
          ))}
          <div className="grid-head add">
            <button className="icon-btn" aria-label="Add column" onClick={addColumn} {...tipProps("Add column")}>
              <Plus size={15} />
            </button>
          </div>
        </div>
        <div className="grid-body" style={{ height: table.rows.length * ROW_H }}>
          {table.rows.slice(first, last).map((row, k) => {
            const r = first + k;
            return (
              <div key={r} className="grid grid-row" style={{ gridTemplateColumns: template, minWidth: 84 + table.columns.length * 132, transform: `translateY(${r * ROW_H}px)` }}>
                <div className="grid-num mono">{r + 1}</div>
                {table.columns.map((col, j) => {
                  const v = row[j] ?? "";
                  const bad = kinds[j] === "number" && v.trim() !== "" && parseNumber(v) === null;
                  return (
                    <input
                      key={j}
                      data-r={r}
                      data-c={j}
                      className={`cell role-${col.role} ${bad ? "bad" : ""} ${kinds[j] === "number" ? "num" : ""}`}
                      value={v}
                      aria-label={`${col.name}, row ${r + 1}`}
                      onChange={(e) => onChange((t) => setCell(t, r, j, e.target.value))}
                      onKeyDown={(e) => onKey(e, r, j)}
                      onPaste={(e) => onPaste(e, r, j)}
                    />
                  );
                })}
                <button className="grid-x row" aria-label={`Remove row ${r + 1}`} onClick={() => removeRow(r)}>
                  <Trash2 size={13} />
                </button>
              </div>
            );
          })}
        </div>
        <button className="grid-add-row" onClick={addRow}>
          <Plus size={14} />
          Add example
        </button>
      </div>
    </div>
  );
}
