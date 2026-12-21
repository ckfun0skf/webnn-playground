import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { create } from "zustand";
import { formatKeys } from "../app/commands";
import type { HyperParam, HyperSchema } from "../core/registry";

/* ------------------------------------------------------------------ */
/* Tooltip (single global host; works for DOM and canvas hovers)       */
/* ------------------------------------------------------------------ */

interface TipState {
  content: ReactNode | null;
  x: number;
  y: number;
  show(x: number, y: number, content: ReactNode): void;
  hide(): void;
}

export const useTip = create<TipState>((set) => ({
  content: null,
  x: 0,
  y: 0,
  show: (x, y, content) => set({ x, y, content }),
  hide: () => set({ content: null }),
}));

/** Kind of the pointer that last moved: tooltips sit above a finger, beside a cursor. */
let lastPointer = "mouse";
if (typeof window !== "undefined") {
  window.addEventListener(
    "pointerdown",
    (e) => {
      lastPointer = e.pointerType;
      // A tap elsewhere dismisses any tooltip; canvases that scrub re-show theirs on move.
      if (e.pointerType !== "mouse") useTip.getState().hide();
    },
    { capture: true, passive: true },
  );
  window.addEventListener("pointermove", (e) => (lastPointer = e.pointerType), { capture: true, passive: true });
  // A tooltip belongs to the page that showed it.
  window.addEventListener("hashchange", () => useTip.getState().hide());
}

export function TooltipHost() {
  const { content, x, y } = useTip();
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: x, top: y });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    let left: number;
    let top: number;
    if (lastPointer === "mouse") {
      left = x + 14;
      top = y + 14;
      if (left + w > window.innerWidth - 8) left = x - w - 14;
      if (top + h > window.innerHeight - 8) top = y - h - 14;
    } else {
      // Keep it clear of the finger: centered above the touch point, below it near the top edge.
      left = Math.min(Math.max(8, x - w / 2), window.innerWidth - w - 8);
      top = y - h - 36;
      if (top < 8) top = y + 36;
    }
    setPos({ left, top });
  }, [x, y, content]);
  if (!content) return null;
  return (
    <div ref={ref} className="tip" style={pos}>
      {content}
    </div>
  );
}

/**
 * Props that attach a hover tooltip to any element. Hover is mouse only: tapping a control
 * should act, not leave a tooltip behind. Pass `tap` for purely informational elements
 * (captions, labels) so a tap on a touch screen reveals the explanation instead.
 */
export function tipProps(content: ReactNode, { tap = false }: { tap?: boolean } = {}) {
  const show = (e: React.PointerEvent) => {
    if (e.pointerType === "mouse") useTip.getState().show(e.clientX, e.clientY, content);
  };
  return {
    onPointerEnter: show,
    onPointerMove: show,
    onPointerLeave: (e: React.PointerEvent) => {
      if (e.pointerType === "mouse") useTip.getState().hide();
    },
    ...(tap
      ? {
          onPointerUp: (e: React.PointerEvent) => {
            if (e.pointerType !== "mouse") useTip.getState().show(e.clientX, e.clientY, content);
          },
          "data-info": "",
        }
      : {}),
  };
}

export function Kbd({ keys }: { keys: string }) {
  return (
    <span className="kbd">
      {formatKeys(keys).map((k, i) => (
        <span key={i}>{k}</span>
      ))}
    </span>
  );
}

export function TipLabel({ label, keys }: { label: string; keys?: string }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
      {label}
      {keys && <Kbd keys={keys} />}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Panel                                                               */
/* ------------------------------------------------------------------ */

export function Panel({
  title,
  icon,
  actions,
  children,
  className = "",
  bodyClass = "panel-body",
  style,
  tour,
}: {
  title?: ReactNode;
  icon?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClass?: string;
  style?: React.CSSProperties;
  /** Anchor for guided lessons (`data-tour`). */
  tour?: string;
}) {
  return (
    <section className={`panel ${className}`} style={style} data-tour={tour}>
      {title !== undefined && (
        <header className="panel-head">
          <div className="panel-title">
            {icon}
            {title}
          </div>
          <div className="spacer" />
          {actions}
        </header>
      )}
      <div className={bodyClass}>{children}</div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Slider                                                              */
/* ------------------------------------------------------------------ */

export function formatNumber(v: number): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1000) return v.toFixed(0);
  if (a >= 100) return v.toFixed(1).replace(/\.0$/, "");
  if (a >= 1) return v.toFixed(2).replace(/\.?0+$/, "");
  if (a >= 0.001) return v.toPrecision(3).replace(/\.?0+$/, "");
  return v.toExponential(1);
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  log,
  onChange,
  format = formatNumber,
  hint,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  log?: boolean;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  hint?: string;
}) {
  const toPos = (v: number) => (log ? (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) : (v - min) / (max - min));
  const fromPos = (p: number) => {
    if (log) {
      const raw = Math.exp(Math.log(min) + p * (Math.log(max) - Math.log(min)));
      const mag = 10 ** Math.floor(Math.log10(raw));
      return Math.round(raw / mag * 10) / 10 * mag;
    }
    const raw = min + p * (max - min);
    const s = step ?? (max - min) / 100;
    return Math.round(raw / s) * s;
  };
  const pos = Math.max(0, Math.min(1, toPos(value)));
  return (
    <label className="field" {...(hint ? tipProps(hint) : {})}>
      <span className="field-label">
        <span {...(hint ? tipProps(hint, { tap: true }) : {})}>{label}</span>
        <span className="field-value">{format(value)}</span>
      </span>
      <input
        className="range"
        type="range"
        min={0}
        max={1000}
        value={Math.round(pos * 1000)}
        style={{ "--fill": `${pos * 100}%` } as React.CSSProperties}
        onChange={(e) => onChange(Number(fromPos(Number(e.target.value) / 1000).toPrecision(6)))}
      />
    </label>
  );
}

/* ------------------------------------------------------------------ */
/* Select (custom, supports rich option previews)                      */
/* ------------------------------------------------------------------ */

export interface SelectOption<T extends string> {
  value: T;
  label: ReactNode;
  hint?: ReactNode;
  preview?: ReactNode;
}

export function Select<T extends string>({
  value,
  options,
  onChange,
  label,
  compact,
}: {
  value: T;
  options: SelectOption<T>[];
  onChange: (v: T) => void;
  label?: ReactNode;
  compact?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [focus, setFocus] = useState(0);
  const btn = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const current = options.find((o) => o.value === value);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (!menu.current?.contains(e.target as Node) && !btn.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
      else if (e.key === "ArrowDown") {
        e.preventDefault();
        setFocus((f) => Math.min(options.length - 1, f + 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setFocus((f) => Math.max(0, f - 1));
      } else if (e.key === "Enter") {
        e.preventDefault();
        onChange(options[focus].value);
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", close);
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("mousedown", close);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [open, focus, options, onChange]);

  const toggle = () => {
    if (!open) {
      setRect(btn.current!.getBoundingClientRect());
      setFocus(Math.max(0, options.findIndex((o) => o.value === value)));
    }
    setOpen(!open);
  };

  const menuStyle: React.CSSProperties = rect
    ? {
        left: rect.left,
        minWidth: Math.max(rect.width, 200),
        ...(rect.bottom + 300 > window.innerHeight ? { bottom: window.innerHeight - rect.top + 4 } : { top: rect.bottom + 4 }),
      }
    : {};

  const control = (
    <div className="select">
      <button ref={btn} type="button" className="select-btn" onClick={toggle} style={compact ? { height: 28 } : undefined}>
        {current?.preview}
        <span>{current?.label}</span>
        <ChevronDown size={14} className="chev" />
      </button>
      {open && (
        <div ref={menu} className="select-menu" style={menuStyle} role="listbox">
          {options.map((o, i) => (
            <button
              key={o.value}
              type="button"
              className={`select-option ${o.value === value ? "selected" : ""} ${i === focus ? "focused" : ""}`}
              onMouseEnter={() => setFocus(i)}
              onClick={() => {
                onChange(o.value);
                setOpen(false);
              }}
            >
              {o.preview}
              <span>
                {o.label}
                {o.hint && <small>{o.hint}</small>}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );

  if (!label) return control;
  return (
    <div className="field">
      <span className="field-label">{label}</span>
      {control}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Segmented / Toggle                                                  */
/* ------------------------------------------------------------------ */

export function Segmented<T extends string | number>({
  value,
  options,
  onChange,
  className = "",
}: {
  value: T;
  options: { value: T; label: ReactNode; tip?: ReactNode }[];
  onChange: (v: T) => void;
  className?: string;
}) {
  return (
    <div className={`segmented ${className}`} role="radiogroup">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={o.value === value}
          className={o.value === value ? "on" : ""}
          onClick={() => onChange(o.value)}
          {...(o.tip ? tipProps(o.tip) : {})}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ label, value, onChange, hint }: { label: ReactNode; value: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <button type="button" role="switch" aria-checked={value} className={`toggle ${value ? "on" : ""}`} onClick={() => onChange(!value)} {...(hint ? tipProps(hint) : {})}>
      <span>{label}</span>
      <span className="toggle-track" />
    </button>
  );
}

/* ------------------------------------------------------------------ */
/* Auto-generated controls from a hyper-parameter schema               */
/* ------------------------------------------------------------------ */

export function HyperControls({
  schema,
  values,
  onChange,
}: {
  schema: HyperSchema;
  values: Record<string, number | boolean>;
  onChange: (key: string, value: number | boolean) => void;
}) {
  return (
    <>
      {Object.entries(schema).map(([key, p]: [string, HyperParam]) =>
        p.kind === "boolean" ? (
          <Toggle key={key} label={p.label} value={Boolean(values[key] ?? p.default)} onChange={(v) => onChange(key, v)} hint={p.hint} />
        ) : (
          <Slider
            key={key}
            label={p.label}
            value={Number(values[key] ?? p.default)}
            min={p.min}
            max={p.max}
            step={p.step}
            log={p.log}
            hint={p.hint}
            onChange={(v) => onChange(key, v)}
          />
        ),
      )}
    </>
  );
}

/* ------------------------------------------------------------------ */
/* Small presentational pieces                                         */
/* ------------------------------------------------------------------ */

export function Stat({ label, value, color, sub }: { label: ReactNode; value: ReactNode; color?: string; sub?: ReactNode }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value" style={color ? { color } : undefined}>
        {value}
      </span>
      {sub && <span className="muted" style={{ fontSize: 11 }}>{sub}</span>}
    </div>
  );
}

/** Tiny curve preview of a scalar function (e.g. activations). */
export function FunctionGlyph({ f, color = "var(--accent)", size = 22, range = 4 }: { f: (x: number) => number; color?: string; size?: number; range?: number }) {
  const pts: string[] = [];
  const n = 24;
  const ys: number[] = [];
  for (let i = 0; i <= n; i += 1) ys.push(f(-range + (2 * range * i) / n));
  const lo = Math.min(...ys, -1);
  const hi = Math.max(...ys, 1);
  for (let i = 0; i <= n; i += 1) {
    const x = 2 + ((size - 4) * i) / n;
    const y = size - 2 - ((ys[i] - lo) / (hi - lo || 1)) * (size - 4);
    pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  return (
    <svg width={size} height={size} style={{ flex: "none", borderRadius: 5, background: "rgba(148,163,184,0.07)" }}>
      <polyline points={pts.join(" ")} fill="none" stroke={color} strokeWidth={1.6} strokeLinejoin="round" />
    </svg>
  );
}
