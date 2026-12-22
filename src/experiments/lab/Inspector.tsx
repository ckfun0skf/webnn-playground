import { Suspense, lazy, useEffect, useState } from "react";
import { Code2, Copy, Lock, Trash2, TriangleAlert } from "lucide-react";
import { Select, Slider, Toggle, formatNumber } from "../../ui/controls";
import { useLibrary } from "../../library/store";
import { BUILTINS } from "../../workflow/builtins";
import { CATEGORIES, PORT_TYPES, defaultProps, type PropDef, type PropValue } from "../../workflow/sdk";
import { sourceOptions } from "../../workflow/sources";
import { TEMPLATES } from "../../workflow/templates";
import { CATEGORY_COLORS } from "./Canvas";
import { shapeOf, useLab } from "./store";
import { TableButton } from "./TableButton";
import { ViewPicture } from "./ViewPicture";

const CodeEditor = lazy(() => import("../../ui/CodeEditor"));

/** The selected component: what it does, its settings, and its code. */
export function Inspector() {
  const { flow, shapes, shapeErrors, selected, report, views } = useLab();
  const node = flow.nodes.find((n) => n.id === selected);
  if (!node) return <Overview />;
  const s = shapeOf(node.type, shapes);
  const r = report?.nodes[node.id];
  const props = { ...(s ? defaultProps(s) : {}), ...node.props };
  const custom = node.type.startsWith("custom:");

  return (
    <div className="wf-inspector" key={node.id}>
      <div className="wf-insp-head" style={{ "--cat": CATEGORY_COLORS[s?.category ?? "custom"] } as React.CSSProperties}>
        <span className="chip">{CATEGORIES[s?.category ?? "custom"]}</span>
        <h3>{s?.label ?? "Missing component"}</h3>
        <p>{s?.summary}</p>
      </div>
      <TextField label="Name" placeholder={s?.label} value={node.name ?? ""} onCommit={(v) => useLab.getState().rename(node.id, v)} />
      {r?.error && (
        <p className="wf-insp-error">
          <TriangleAlert size={13} />
          {r.error}
        </p>
      )}
      {shapeErrors[node.type] && (
        <p className="wf-insp-error">
          <TriangleAlert size={13} />
          {shapeErrors[node.type]}
        </p>
      )}
      {r && !r.error && (
        <div className="wf-insp-facts">
          {r.info.map((l, i) => (
            <span key={i}>{l}</span>
          ))}
          <span>
            {r.weights ? (
              <>
                {r.learns === "none" && <Lock size={11} />} {r.weights.toLocaleString()} weights ·{" "}
                {r.learns === "none" ? "fixed: they never change" : r.learns === "both" ? "learn by gradient descent or evolution" : `learn by ${r.learns === "gradient" ? "gradient descent" : "evolution"} only`}
              </>
            ) : (
              "No weights: nothing to learn"
            )}
          </span>
        </div>
      )}
      {(() => {
        const v = views[node.id];
        if (!v || r?.error) return null;
        if ("error" in v)
          return (
            <p className="wf-insp-error">
              <TriangleAlert size={13} />
              Its view failed: {v.error}
            </p>
          );
        return v.views.length ? (
          <div className="wf-insp-views">
            {v.views.map((view, i) => (
              <ViewPicture key={i} view={view} size="full" />
            ))}
          </div>
        ) : null;
      })()}
      {s && Object.keys(s.props).length > 0 && (
        <div className="wf-props">
          {Object.entries(s.props).map(([key, def]) => (
            <PropField key={key} nodeId={node.id} name={key} def={def} value={props[key]} onChange={(v) => useLab.getState().setProp(node.id, key, v)} />
          ))}
        </div>
      )}
      {s && (s.inputs.length > 0 || s.outputs.length > 0) && (
        <div className="wf-insp-ports">
          {s.inputs.map((p) => (
            <span key={`i${p.name}`}>
              <i style={{ background: PORT_TYPES[p.type].color }} />
              in · {p.label ?? p.name} <small>{PORT_TYPES[p.type].label}</small>
            </span>
          ))}
          {s.outputs.map((p) => (
            <span key={`o${p.name}`}>
              <i style={{ background: PORT_TYPES[p.type].color }} />
              out · {p.label ?? p.name} <small>{PORT_TYPES[p.type].label}</small>
            </span>
          ))}
        </div>
      )}
      <CodeSection type={node.type} nodeId={node.id} custom={custom} />
      <button className="btn ghost wf-delete" onClick={() => useLab.getState().deleteNode(node.id)}>
        <Trash2 size={14} />
        Remove from the workflow
      </button>
    </div>
  );
}

function PropField({ nodeId, name, def, value, onChange }: { nodeId: string; name: string; def: PropDef; value: PropValue; onChange: (v: PropValue) => void }) {
  const library = useLibrary((s) => s.items);
  useEffect(() => {
    if (def.kind === "source" && !useLibrary.getState().loaded) void useLibrary.getState().refresh();
  }, [def.kind]);
  if (def.kind === "number") return <Slider label={def.label} value={Number(value)} min={def.min} max={def.max} step={def.step} log={def.log} onChange={onChange} hint={def.hint} />;
  if (def.kind === "boolean") return <Toggle label={def.label} value={Boolean(value)} onChange={onChange} hint={def.hint} />;
  if (def.kind === "select") return <Select label={def.label} value={String(value)} options={def.options} onChange={onChange} />;
  if (def.kind === "source" && def.source === "table") return <TableButton nodeId={nodeId} prop={name} value={String(value)} label={def.label} />;
  if (def.kind === "source") return <Select label={def.label} value={String(value)} options={sourceOptions(def.source, library)} onChange={onChange} />;
  if (def.kind === "color")
    return (
      <label className="wf-color-field">
        <span>{def.label}</span>
        <input type="color" value={String(value)} onChange={(e) => onChange(e.target.value)} />
        {def.hint && <small>{def.hint}</small>}
      </label>
    );
  return <TextField label={def.label} hint={def.hint} value={String(value)} onCommit={onChange} multiline={def.kind === "text" && def.multiline} />;
}

/** Text that applies when you finish typing (Enter or leaving the field), not on every key. */
function TextField({ label, hint, value, placeholder, multiline, onCommit }: { label: string; hint?: string; value: string; placeholder?: string; multiline?: boolean; onCommit: (v: string) => void }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const done = () => draft !== value && onCommit(draft);
  return (
    <label className="wf-text-field">
      <span>{label}</span>
      {multiline ? (
        <textarea className="input" rows={4} value={draft} placeholder={placeholder} onChange={(e) => setDraft(e.target.value)} onBlur={done} />
      ) : (
        <input className="input" value={draft} placeholder={placeholder} onChange={(e) => setDraft(e.target.value)} onBlur={done} onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()} />
      )}
      {hint && <small>{hint}</small>}
    </label>
  );
}

/** A built-in component's code, to read and copy; your own, to edit. */
function CodeSection({ type, nodeId, custom }: { type: string; nodeId: string; custom: boolean }) {
  const flow = useLab((s) => s.flow);
  const id = type.slice("custom:".length);
  const saved = custom ? (flow.custom.find((c) => c.id === id)?.code ?? "") : (BUILTINS[type]?.code ?? "");
  const [open, setOpen] = useState(custom);
  const [draft, setDraft] = useState(saved);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => setDraft(saved), [saved]);

  const copy = async () => {
    const t = await useLab.getState().newComponent(type);
    // This component now runs your copy, wired the same way.
    useLab.setState((s) => ({ flow: { ...s.flow, nodes: s.flow.nodes.map((n) => (n.id === nodeId ? { ...n, type: t } : n)) } }));
    useLab.getState().select(nodeId);
    useLab.getState().restart();
  };
  const apply = async () => {
    setBusy(true);
    setError(await useLab.getState().saveComponent(id, draft));
    setBusy(false);
  };

  return (
    <div className="wf-code">
      <button className="btn ghost sm" onClick={() => setOpen(!open)} aria-expanded={open}>
        <Code2 size={14} />
        {open ? "Hide the code" : custom ? "Edit the code" : "Read the code"}
      </button>
      {open && (
        <>
          <div className="wf-code-editor">
            <Suspense fallback={<div className="spinner" />}>
              <CodeEditor value={draft} onChange={custom ? setDraft : undefined} readOnly={!custom} />
            </Suspense>
          </div>
          {error && (
            <p className="wf-insp-error">
              <TriangleAlert size={13} />
              {error}
            </p>
          )}
          {custom ? (
            <button className="btn primary sm" onClick={apply} disabled={busy || draft === saved}>
              Apply
            </button>
          ) : (
            <button className="btn sm" onClick={copy}>
              <Copy size={14} />
              Edit a copy of it
            </button>
          )}
        </>
      )}
    </div>
  );
}

/** Nothing selected: what the workflow is, and where to start. */
export function Overview() {
  const { report, flow } = useLab();
  const broken = report ? Object.values(report.nodes).filter((n) => n.error).length : 0;
  return (
    <div className="wf-inspector">
      <div className="wf-insp-head">
        <h3>Your workflow</h3>
        <p>
          {flow.nodes.length === 0
            ? "Add components from the list, then wire an output to an input."
            : broken
              ? `${broken} component${broken > 1 ? "s need" : " needs"} attention: tap one to see why.`
              : report?.methods.length
                ? `Ready to train ${formatNumber(report.weights)} weights by ${report.methods.map((m) => (m === "gradient" ? "gradient descent" : "neuroevolution")).join(" or ")}.`
                : "Add a goal to learn from (an error to shrink) or a world to play (a score to raise)."}
        </p>
      </div>
      <div className="wf-templates">
        <b>Start from</b>
        {TEMPLATES.map((t) => (
          <button key={t.id} className="wf-template" onClick={() => useLab.getState().load(t.id)}>
            <b>{t.label}</b>
            <small>{t.summary}</small>
          </button>
        ))}
      </div>
    </div>
  );
}
