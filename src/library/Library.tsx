import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, Check, Code2, Database, Dna, Download, FileText, FileUp, GraduationCap, Network, Pencil, Sparkles, Trash2, Wand2, Workflow as WorkflowIcon } from "lucide-react";
import { navigate, useRoute } from "../app/router";
import { useCommands } from "../app/commands";
import { downloadNetworkFile, exportOnnxNetwork, importOnnxNetwork } from "../core/model/io";
import { parseCsv } from "../data/csv";
import { tipProps } from "../ui/controls";
import { actionsFor } from "./actions";
import { foldEncoding, shapeOf } from "./convert";
import { loadAsset, uniqueName, useLibrary } from "./store";
import { KIND_LABEL, ORIGIN_LABEL, type Asset, type AssetKind, type AssetMeta, type NewAsset } from "./types";
import "./library.css";

const KIND_ICON = { network: Network, dataset: Database, text: FileText, code: Code2 };
const KINDS: AssetKind[] = ["network", "dataset", "text", "code"];
const FILE_FORMAT = "webnn-playground/asset";

const fileSafe = (s: string) => s.replace(/[^\w.-]+/g, "-").replace(/^-+|-+$/g, "").toLowerCase() || "asset";

function when(t: number): string {
  const d = (Date.now() - t) / 1000;
  if (d < 60) return "just now";
  if (d < 3600) return `${Math.round(d / 60)} min ago`;
  if (d < 86400) return `${Math.round(d / 3600)} h ago`;
  return new Date(t).toLocaleDateString();
}

function metricLine(m: AssetMeta): string | null {
  const x = m.metrics;
  if (!x) return null;
  if (x.accuracy !== undefined) return `${Math.round(x.accuracy * 100)}% right`;
  if (x.fitness !== undefined) return `fitness ${Math.round(x.fitness * 10) / 10}`;
  if (x.loss !== undefined) return `error ${x.loss.toFixed(2)}`;
  return null;
}

/** Turns a dropped or chosen file into an asset. */
async function fileToAsset(f: File): Promise<NewAsset> {
  const base = f.name.replace(/\.[^.]+$/, "");
  const ext = f.name.split(".").pop()?.toLowerCase();
  if (ext === "onnx") {
    const network = importOnnxNetwork(new Uint8Array(await f.arrayBuffer()), base);
    const outputs = network.layers.at(-1)!.units;
    return {
      kind: "network",
      name: uniqueName(base, "network"),
      summary: shapeOf(network),
      origin: "import",
      trained: true,
      format: "mlp",
      inputs: network.inputSize,
      outputs,
      body: { format: "mlp", network, inputs: Array.from({ length: network.inputSize }, (_, i) => ({ name: `input ${i + 1}`, kind: "number" })), outputs: Array.from({ length: outputs }, (_, i) => ({ name: `output ${i + 1}`, kind: "number" })) },
    };
  }
  const text = await f.text();
  if (ext === "json") {
    const parsed = JSON.parse(text);
    if (parsed?.format !== FILE_FORMAT || !parsed.asset?.kind) throw new Error(`“${f.name}” is not a saved library item.`);
    const { id: _id, createdAt: _c, updatedAt: _u, bytes: _b, ...rest } = parsed.asset as Asset;
    return { ...rest, name: uniqueName(rest.name, rest.kind) } as NewAsset;
  }
  if (ext === "csv" || ext === "tsv") {
    const rows = parseCsv(text);
    if (rows.length < 2) throw new Error(`“${f.name}” has no examples.`);
    const [head, ...body] = rows;
    const table = { columns: head.map((name, j) => ({ name: name.trim() || `column ${j + 1}`, role: j === head.length - 1 ? ("output" as const) : ("input" as const) })), rows: body };
    return { kind: "dataset", name: uniqueName(base, "dataset"), summary: `${body.length} examples · ${head.length - 1} inputs → ${head.at(-1)}`, origin: "import", body: { table } };
  }
  if (ext === "js" || ext === "mjs") {
    const role = /export\s+(async\s+)?function\s+sessionStart/.test(text) ? "environment" : /export\s+(async\s+)?function\s+generate/.test(text) ? "generator" : null;
    if (!role) throw new Error(`“${f.name}” exports neither sessionStart() (an environment) nor generate() (examples).`);
    return { kind: "code", name: uniqueName(base, "code"), summary: `${role === "environment" ? "Environment" : "Example generator"} · ${text.split("\n").length} lines`, origin: "import", role, body: { role, source: text } };
  }
  return { kind: "text", name: uniqueName(base, "text"), summary: `${text.length.toLocaleString()} characters`, origin: "import", body: { text } };
}

function AssetCard({ meta, highlight }: { meta: AssetMeta; highlight: boolean }) {
  const { rename, remove } = useLibrary();
  const [editing, setEditing] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const ref = useRef<HTMLElement>(null);
  const actions = actionsFor(meta);
  const Icon = meta.kind === "network" && meta.format === "gpt" ? Sparkles : meta.kind === "network" && meta.format === "workflow" ? WorkflowIcon : KIND_ICON[meta.kind];
  const metric = metricLine(meta);

  useEffect(() => {
    if (highlight) ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [highlight]);

  const withAsset = async (label: string, fn: (a: Asset) => void | Promise<void>) => {
    setBusy(label);
    setError(null);
    try {
      const a = await loadAsset(meta.id);
      if (!a) throw new Error("It is no longer in the library.");
      await fn(a);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <article ref={ref} className={`asset ${meta.kind} ${highlight ? "highlight" : ""}`} data-tour={`asset-${meta.id}`}>
      <header className="asset-head">
        <span className={`asset-icon ${meta.kind} ${meta.origin}`}>
          <Icon size={17} />
        </span>
        <div className="asset-title">
          {editing ? (
            <input
              className="text-input"
              autoFocus
              defaultValue={meta.name}
              aria-label="Name"
              onBlur={(e) => {
                const v = e.target.value.trim();
                if (v && v !== meta.name) void rename(meta.id, v);
                setEditing(false);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setEditing(false);
              }}
            />
          ) : (
            <button className="asset-name" onClick={() => setEditing(true)} {...tipProps("Rename")}>
              {meta.name}
              <Pencil size={12} />
            </button>
          )}
          <span className="asset-sub">
            <span className={`origin-badge ${meta.origin}`}>{meta.kind === "code" ? (meta.role === "environment" ? "Environment" : "Example generator") : meta.kind === "network" ? ORIGIN_LABEL[meta.origin] : meta.origin === "import" ? "Imported" : KIND_LABEL[meta.kind].replace(/s$/, "")}</span>
            <span className="muted">{when(meta.updatedAt)}</span>
          </span>
        </div>
        {metric && <span className="asset-metric mono">{metric}</span>}
      </header>
      <p className="asset-summary">{meta.summary}</p>
      {actions.length > 0 && (
        <div className="asset-actions">
          {actions.map((a) => {
            const AIcon = a.icon;
            return (
              <button key={a.id} className="btn sm primary-soft" disabled={!!busy} onClick={() => withAsset(a.id, a.run)}>
                <AIcon size={14} />
                {busy === a.id ? "Opening…" : a.label}
                <ArrowRight size={13} />
              </button>
            );
          })}
        </div>
      )}
      <footer className="asset-foot">
        <button
          className="icon-btn sm"
          aria-label="Download"
          {...tipProps("Download (to share or back up)")}
          onClick={() =>
            withAsset("download", (a) => downloadNetworkFile(`${fileSafe(a.name)}.json`, JSON.stringify({ format: FILE_FORMAT, version: 1, asset: a }), "application/json"))
          }
        >
          <Download size={14} />
        </button>
        {meta.kind === "network" && meta.format === "mlp" && !meta.encoded && (
          <button
            className="btn sm ghost"
            {...tipProps("Download as ONNX, for other AI tools")}
            onClick={() =>
              withAsset("onnx", (a) => {
                if (a.kind !== "network" || a.body.format !== "mlp") return;
                const n = a.body.encoding ? foldEncoding(a.body.network, a.body.encoding) : a.body.network;
                downloadNetworkFile(`${fileSafe(a.name)}.onnx`, exportOnnxNetwork(n) as BlobPart, "application/octet-stream");
              })
            }
          >
            ONNX
          </button>
        )}
        <span className="spacer" />
        <span className="muted small">{meta.bytes > 1e6 ? `${(meta.bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(meta.bytes / 1000))} kB`}</span>
        {confirm ? (
          <>
            <button className="btn sm danger" onClick={() => void remove(meta.id)}>
              <Check size={13} />
              Delete
            </button>
            <button className="btn sm ghost" onClick={() => setConfirm(false)}>
              Keep
            </button>
          </>
        ) : (
          <button className="icon-btn sm" aria-label="Delete" onClick={() => setConfirm(true)} {...tipProps("Delete")}>
            <Trash2 size={14} />
          </button>
        )}
      </footer>
      {error && <p className="issues-inline error">{error}</p>}
    </article>
  );
}

/** How the pieces connect: each tool is a way of turning one kind of thing into another. */
function ConnectionMap() {
  return (
    <div className="conn-map" aria-label="How things connect">
      <span className="conn-node code">
        <Code2 size={14} /> Code
      </span>
      <span className="conn-edge">makes</span>
      <span className="conn-node dataset">
        <Database size={14} /> Examples
      </span>
      <span className="conn-edge">
        <GraduationCap size={12} /> supervised
      </span>
      <span className="conn-node network">
        <Network size={14} /> Network
      </span>
      <span className="conn-edge">
        <Dna size={12} /> evolves in
      </span>
      <span className="conn-node code">
        <Code2 size={14} /> Environment
      </span>
      <span className="conn-break" />
      <span className="conn-node dataset">
        <Database size={14} /> Examples
      </span>
      <span className="conn-edge">as lines</span>
      <span className="conn-node text">
        <FileText size={14} /> Text
      </span>
      <span className="conn-edge">
        <Sparkles size={12} /> next token
      </span>
      <span className="conn-node network">
        <Sparkles size={14} /> GPT
      </span>
    </div>
  );
}

export default function Library() {
  const { items, loaded, refresh, save } = useLibrary();
  const route = useRoute();
  const highlight = route.query.get("item");
  const [kind, setKind] = useState<AssetKind | "all">("all");
  const [error, setError] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);

  useEffect(() => void refresh(), [refresh]);
  useEffect(() => {
    const h = items.find((i) => i.id === highlight);
    if (h) setKind("all");
  }, [highlight, items]);

  const counts = useMemo(() => Object.fromEntries(KINDS.map((k) => [k, items.filter((i) => i.kind === k).length])) as Record<AssetKind, number>, [items]);
  const shown = kind === "all" ? items : items.filter((i) => i.kind === kind);

  useCommands("library", [{ id: "library-import", label: "Import into library", group: "Library", icon: FileUp, run: () => file.current?.click() }]);

  return (
    <div className="library">
      <header className="library-head">
        <div>
          <h1>Library</h1>
          <p className="muted">Everything you make, ready to plug into something else.</p>
        </div>
        <div className="spacer" />
        <button className="btn" onClick={() => file.current?.click()}>
          <FileUp size={15} />
          Import
        </button>
        <input
          ref={file}
          type="file"
          hidden
          multiple
          accept=".json,.onnx,.csv,.tsv,.txt,.md,.js,.mjs"
          onChange={async (e) => {
            const files = [...(e.target.files ?? [])];
            e.target.value = "";
            setError(null);
            for (const f of files) {
              try {
                await save(await fileToAsset(f));
              } catch (err) {
                setError(err instanceof Error ? err.message : String(err));
              }
            }
          }}
        />
      </header>

      <ConnectionMap />

      {error && <p className="issues-inline error">{error}</p>}

      {loaded && items.length === 0 ? (
        <div className="library-empty">
          <b>Nothing saved yet</b>
          <p className="muted">Save examples, text, code and networks from any tool, and they show up here — ready to use in the others.</p>
          <div className="library-empty-actions">
            <button className="btn primary" onClick={() => navigate("builder")}>
              <Wand2 size={15} />
              Build a network
            </button>
            <button className="btn" onClick={() => navigate("evolution")}>
              <Dna size={15} />
              Evolve agents
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="library-filter" role="tablist">
            <button role="tab" aria-selected={kind === "all"} className={kind === "all" ? "on" : ""} onClick={() => setKind("all")}>
              All <span className="mono">{items.length}</span>
            </button>
            {KINDS.filter((k) => counts[k] > 0).map((k) => {
              const Icon = KIND_ICON[k];
              return (
                <button key={k} role="tab" aria-selected={kind === k} className={kind === k ? "on" : ""} onClick={() => setKind(k)}>
                  <Icon size={13} />
                  {KIND_LABEL[k]} <span className="mono">{counts[k]}</span>
                </button>
              );
            })}
          </div>
          <div className="asset-grid">
            {shown.map((m) => (
              <AssetCard key={m.id} meta={m} highlight={m.id === highlight} />
            ))}
          </div>
        </>
      )}
    </div>
  );
}
