import { useMemo, useRef, useState } from "react";
import { AlertTriangle, Check, Download, FileDown, X } from "lucide-react";
import { parseCsv, toCsv } from "../../../data/csv";
import { formatNumber, Panel, Select } from "../../../ui/controls";
import { CLASS_COLORS } from "../../../ui/canvas";
import { useBuilder } from "../store";
import type { TabularTrainer } from "../trainer";
import { download, fileSafe } from "./ExamplesStep";
import { SaveButton } from "../../../library/SaveButton";
import { supervisedAsset } from "../library";

const shortNum = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : formatNumber(v));

function AskForm({ t }: { t: TabularTrainer }) {
  const width = useBuilder((s) => s.table?.columns.length ?? 0);
  const [values, setValues] = useState<Record<number, string>>(() =>
    Object.fromEntries(t.data.features.map((f) => [f.column, f.kind === "number" ? shortNum(f.mean) : f.categories[0]])),
  );
  const row = Array.from({ length: width }, (_, j) => values[j] ?? "");
  const p = t.predictRow(row);

  return (
    <Panel title="Ask it" className="ask" bodyClass="ask-body">
      <div className="ask-inputs" data-tour="builder-try">
        {t.data.features.map((f) =>
          f.kind === "number" ? (
            <label key={f.column} className="field">
              <span className="field-label">
                {f.name}
                <span className="field-value muted">
                  {shortNum(f.min)} – {shortNum(f.max)}
                </span>
              </span>
              <input className="text-input mono" inputMode="decimal" value={values[f.column] ?? ""} onChange={(e) => setValues({ ...values, [f.column]: e.target.value })} />
            </label>
          ) : (
            <Select key={f.column} label={f.name} value={values[f.column] ?? f.categories[0]} onChange={(v) => setValues({ ...values, [f.column]: v })} options={f.categories.map((c) => ({ value: c, label: c }))} />
          ),
        )}
      </div>
      <div className="ask-answer" aria-live="polite">
        {!p ? (
          <span className="muted">Fill in every number to get an answer.</span>
        ) : p.kind === "category" ? (
          <>
            <div className="answer-main">
              <span className="muted">Answer</span>
              <b style={{ color: CLASS_COLORS[p.best % CLASS_COLORS.length] }}>{p.label}</b>
              <span className="mono muted">{Math.round(p.probs[p.best] * 100)}% sure</span>
            </div>
            <div className="prob-bars">
              {p.probs
                .map((v, i) => ({ v, i }))
                .sort((a, b) => b.v - a.v)
                .slice(0, 6)
                .map(({ v, i }) => (
                  <div key={i} className="prob-row">
                    <span>{(t.data.target.kind === "category" && t.data.target.categories[i]) || i}</span>
                    <div className="prob-track">
                      <i style={{ width: `${v * 100}%`, background: CLASS_COLORS[i % CLASS_COLORS.length] }} />
                    </div>
                    <span className="mono">{Math.round(v * 100)}%</span>
                  </div>
                ))}
            </div>
          </>
        ) : (
          p.values.map((v) => (
            <div key={v.name} className="answer-main">
              <span className="muted">{v.name}</span>
              <b>{shortNum(v.value)}</b>
            </div>
          ))
        )}
      </div>
    </Panel>
  );
}

function CheckPanel({ t }: { t: TabularTrainer }) {
  const table = useBuilder((s) => s.table)!;
  const heldBack = t.test.length > 0;
  const indices = heldBack ? t.test : t.train;
  const epoch = t.epoch;
  const rows = useMemo(() => {
    const out = t.outputs(indices);
    const D = t.data.outDim;
    return indices.slice(0, 200).map((idx, i) => {
      const raw = table.rows[t.data.rowIndex[idx]];
      const pred = Array.from(out.subarray(i * D, (i + 1) * D));
      return { idx, raw, pred };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t, indices, table, epoch]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const confusion = useMemo(() => (t.data.task === "classification" ? t.confusion(indices) : null), [t, indices, epoch]);
  const target = t.data.target;
  const shownInputs = t.data.features.slice(0, 3);

  return (
    <Panel title={heldBack ? "How it does on held-back examples" : "How it does on its examples"} className="check">
      {confusion && target.kind === "category" && (
        <div className="confusion">
          <div className="confusion-grid" style={{ gridTemplateColumns: `auto repeat(${target.categories.length}, minmax(34px, 1fr))` }}>
            <span className="confusion-corner muted">real ↓ · guess →</span>
            {target.categories.map((c) => (
              <span key={c} className="confusion-head">
                {c}
              </span>
            ))}
            {confusion.map((row, a) => {
              const total = row.reduce((x, y) => x + y, 0) || 1;
              return [
                <span key={`h${a}`} className="confusion-head row">
                  {target.categories[a]}
                </span>,
                ...row.map((n, b) => (
                  <span key={`${a}-${b}`} className={`confusion-cell ${a === b ? "hit" : n ? "miss" : ""}`} style={{ "--v": n / total } as React.CSSProperties}>
                    {n || ""}
                  </span>
                )),
              ];
            })}
          </div>
        </div>
      )}
      <div className="check-table">
        <table>
          <thead>
            <tr>
              {shownInputs.map((f) => (
                <th key={f.column}>{f.name}</th>
              ))}
              <th className="role-output">{target.kind === "category" ? target.name : target.columns[0].name}</th>
              <th>Guess</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ idx, raw, pred }) => {
              if (target.kind === "category") {
                const best = pred.indexOf(Math.max(...pred));
                const real = raw[target.column];
                const ok = target.categories[best] === real.trim();
                return (
                  <tr key={idx} className={ok ? "" : "wrong"}>
                    {shownInputs.map((f) => (
                      <td key={f.column}>{raw[f.column]}</td>
                    ))}
                    <td>{real}</td>
                    <td>
                      {ok ? <Check size={13} className="good" /> : <X size={13} className="bad" />} {target.categories[best]}
                    </td>
                  </tr>
                );
              }
              const c = target.columns[0];
              const guess = pred[0] * c.std + c.mean;
              return (
                <tr key={idx}>
                  {shownInputs.map((f) => (
                    <td key={f.column}>{raw[f.column]}</td>
                  ))}
                  <td>{raw[c.column]}</td>
                  <td>
                    {shortNum(guess)} <span className="muted">({guess - Number(raw[c.column]) >= 0 ? "+" : ""}{shortNum(guess - Number(raw[c.column]))})</span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

function ExportPanel({ t }: { t: TabularTrainer }) {
  const name = useBuilder((s) => s.name);
  const running = useBuilder((s) => s.running);
  const table = useBuilder((s) => s.table)!;
  const file = useRef<HTMLInputElement>(null);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);

  const predictFile = async (f: File) => {
    const rows = parseCsv(await f.text());
    const header = (rows[0] ?? []).map((h) => h.trim().toLowerCase());
    const where = t.data.features.map((feat) => header.indexOf(feat.name.trim().toLowerCase()));
    const missing = t.data.features.filter((_, i) => where[i] < 0).map((feat) => `“${feat.name}”`);
    if (missing.length) {
      setMessage({ ok: false, text: `The file needs a header row with ${missing.join(", ")}.` });
      return;
    }
    const target = t.data.target;
    const extra = target.kind === "category" ? [`predicted ${target.name}`, "confidence"] : target.columns.map((c) => `predicted ${c.name}`);
    let failed = 0;
    const out = rows.slice(1).map((r) => {
      const aligned = new Array<string>(table.columns.length).fill("");
      t.data.features.forEach((feat, i) => (aligned[feat.column] = r[where[i]] ?? ""));
      const p = t.predictRow(aligned);
      if (!p) {
        failed += 1;
        return [...r, ...extra.map(() => "")];
      }
      return [...r, ...(p.kind === "category" ? [p.label, p.probs[p.best].toFixed(3)] : p.values.map((v) => String(Number(v.value.toPrecision(6)))))];
    });
    download(`${fileSafe(f.name.replace(/\.[^.]+$/, ""))}-predictions.csv`, toCsv([[...rows[0], ...extra], ...out]), "text/csv");
    setMessage({ ok: failed === 0, text: `Predicted ${out.length - failed} rows${failed ? `; ${failed} had unreadable inputs` : ""}.` });
  };

  return (
    <Panel title="Take it with you" className="take">
      <div className="take-actions">
        <button className="btn" onClick={() => file.current?.click()}>
          <FileDown size={14} />
          Predict a CSV file
        </button>
        <button className="btn" onClick={() => download(`${fileSafe(name)}-model.json`, JSON.stringify(t.export(name)), "application/json")}>
          <Download size={14} />
          Download model
        </button>
        <SaveButton key={running ? "live" : t.epoch} label="Save to library" tip="Keep this trained network; use it in other tools" make={supervisedAsset} tour="builder-save" />
      </div>
      {message && (
        <p className={`take-note ${message.ok ? "good" : "bad"}`}>
          {message.ok ? <Check size={14} /> : <AlertTriangle size={14} />}
          {message.text}
        </p>
      )}
      <input
        ref={file}
        type="file"
        accept=".csv,.tsv,.txt,text/csv"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          e.target.value = "";
          if (f) void predictFile(f);
        }}
      />
    </Panel>
  );
}

export function UseStep() {
  const t = useBuilder((s) => s.trainer);
  useBuilder((s) => s.tick);
  if (!t) return null;
  return (
    <div className="use-step">
      <AskForm t={t} />
      <CheckPanel t={t} />
      <ExportPanel t={t} />
    </div>
  );
}
