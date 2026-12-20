import { useEffect, useState } from "react";
import { Code2, Database, FileText, Network, Sparkles } from "lucide-react";
import { tableToText } from "../../data/generator";
import { loadAsset, useLibrary } from "../../library/store";
import type { Asset, AssetMeta } from "../../library/types";
import { useGenerator } from "./GeneratorDialog";
import { openGpt, openSupervised } from "./library";
import { useBuilder } from "./store";
import { useGpt } from "./gpt/store";

/** What each method can start from in the library, and how. */
const PICKS: Record<string, { fits(m: AssetMeta): boolean; open(a: Asset): void }> = {
  supervised: {
    fits: (m) => m.kind === "dataset" || (m.kind === "code" && m.role === "generator") || (m.kind === "network" && m.format === "mlp" && (m.origin === "supervised" || m.origin === "design")),
    open: (a) => {
      if (a.kind === "dataset") useBuilder.getState().loadTable(a.name, a.body.table);
      else if (a.kind === "code") useGenerator.getState().show(a.body.source, a.name);
      else openSupervised(a);
    },
  },
  language: {
    fits: (m) => m.kind === "text" || m.kind === "dataset" || (m.kind === "code" && m.role === "generator") || (m.kind === "network" && m.format === "gpt"),
    open: (a) => {
      if (a.kind === "text") useGpt.getState().setText(a.name, a.body.text);
      else if (a.kind === "dataset") useGpt.getState().setText(a.name, tableToText(a.body.table));
      else if (a.kind === "code") useGenerator.getState().show(a.body.source, a.name);
      else openGpt(a);
    },
  },
};

const ICON = { network: Network, dataset: Database, text: FileText, code: Code2 };

export function LibraryPicks({ method }: { method: keyof typeof PICKS }) {
  const items = useLibrary((s) => s.items);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => void useLibrary.getState().refresh(), []);
  const pick = PICKS[method];
  const list = items.filter(pick.fits).slice(0, 12);
  if (!list.length) return null;
  return (
    <div className="library-picks">
      <h3>From your library</h3>
      <div className="library-pick-row">
        {list.map((m) => {
          const Icon = m.kind === "network" && m.format === "gpt" ? Sparkles : ICON[m.kind];
          return (
            <button
              key={m.id}
              className="library-pick"
              onClick={async () => {
                setError(null);
                try {
                  const a = await loadAsset(m.id);
                  if (!a) throw new Error("It is no longer in the library.");
                  pick.open(a);
                } catch (e) {
                  setError(e instanceof Error ? e.message : String(e));
                }
              }}
            >
              <Icon size={15} />
              <span>
                <b>{m.name}</b>
                <small>{m.summary}</small>
              </span>
            </button>
          );
        })}
      </div>
      {error && <p className="issues-inline error">{error}</p>}
    </div>
  );
}
