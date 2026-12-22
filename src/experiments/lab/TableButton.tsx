import { Suspense, lazy, useEffect, useState } from "react";
import { FileUp, Table2 } from "lucide-react";
import { useLibrary } from "../../library/store";
import { Select } from "../../ui/controls";
import { sourceOptions } from "../../workflow/sources";
import { useLab } from "./store";

const TableDialog = lazy(() => import("./TableDialog"));

/** The table a component learns from: pick one, import a CSV, or type the examples in. */
export function TableButton({ nodeId, prop, value, label = "Examples" }: { nodeId: string; prop: string; value: string; label?: string }) {
  const library = useLibrary((s) => s.items);
  const [open, setOpen] = useState<"edit" | "import" | null>(null);
  useEffect(() => {
    if (!useLibrary.getState().loaded) void useLibrary.getState().refresh();
  }, []);
  return (
    <div className="wf-table">
      <Select label={label} value={value} options={sourceOptions("table", library)} onChange={(v) => useLab.getState().setProp(nodeId, prop, v)} />
      <button className="btn sm" onClick={() => setOpen("edit")}>
        <Table2 size={14} />
        Edit or type in
      </button>
      <button className="btn sm" onClick={() => setOpen("import")}>
        <FileUp size={14} />
        Import CSV
      </button>
      {open && (
        <Suspense fallback={null}>
          <TableDialog nodeId={nodeId} prop={prop} value={value} importing={open === "import"} onClose={() => setOpen(null)} />
        </Suspense>
      )}
    </div>
  );
}
