import { useState } from "react";
import { Check, Library, Save } from "lucide-react";
import { navigate } from "../app/router";
import { tipProps } from "../ui/controls";
import { useLibrary } from "./store";
import type { NewAsset } from "./types";

/**
 * Saves something to the library. `make` builds the asset at click time; after saving the
 * button links to it in the library.
 */
export function SaveButton({ make, label = "Save to library", tip, tour, small = true }: { make: () => NewAsset | Promise<NewAsset>; label?: string; tip?: string; tour?: string; small?: boolean }) {
  const save = useLibrary((s) => s.save);
  const [state, setState] = useState<{ kind: "idle" } | { kind: "saving" } | { kind: "saved"; id: string } | { kind: "error"; message: string }>({ kind: "idle" });

  if (state.kind === "saved")
    return (
      <span className="save-done">
        <Check size={14} /> Saved
        <button className="link-btn" onClick={() => navigate(`library?item=${state.id}`)}>
          <Library size={13} />
          Open library
        </button>
      </span>
    );

  return (
    <>
      <button
        className={`btn ${small ? "sm" : ""}`}
        data-tour={tour}
        disabled={state.kind === "saving"}
        onClick={async () => {
          setState({ kind: "saving" });
          try {
            const meta = await save(await make());
            setState({ kind: "saved", id: meta.id });
          } catch (e) {
            setState({ kind: "error", message: e instanceof Error ? e.message : String(e) });
          }
        }}
        {...(tip ? tipProps(tip) : {})}
      >
        <Save size={14} />
        {label}
      </button>
      {state.kind === "error" && <span className="save-error">{state.message}</span>}
    </>
  );
}
