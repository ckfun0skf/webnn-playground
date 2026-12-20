import type { Role } from "../../data/table";
import { tipProps } from "../../ui/controls";

const ROLES: { id: Role; label: string; tip: string }[] = [
  { id: "input", label: "In", tip: "Input: the network sees this value" },
  { id: "output", label: "Out", tip: "Output: the answer the network learns to predict" },
  { id: "ignore", label: "Skip", tip: "Skip: not used" },
];

/** Three-way switch for what a column is used for. */
export function RolePicker({ value, onChange }: { value: Role; onChange: (r: Role) => void }) {
  return (
    <div className="role-picker" role="radiogroup" aria-label="Column use">
      {ROLES.map((r) => (
        <button key={r.id} role="radio" aria-checked={value === r.id} className={`role-opt ${r.id} ${value === r.id ? "on" : ""}`} onClick={() => onChange(r.id)} {...tipProps(r.tip)}>
          {r.label}
        </button>
      ))}
    </div>
  );
}
