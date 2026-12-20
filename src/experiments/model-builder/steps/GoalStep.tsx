import { ArrowRight, Check } from "lucide-react";
import { navigate } from "../../../app/router";
import { builderMethods, useWizard } from "../methods";

export function GoalStep() {
  const method = useWizard((s) => s.method);
  const setMethod = useWizard((s) => s.setMethod);
  const selected = builderMethods.has(method) ? builderMethods.get(method) : builderMethods.list()[0];
  const Sources = selected.sources?.Component;

  return (
    <div className="goal">
      <div className="method-grid" style={{ gridTemplateColumns: `repeat(${builderMethods.list().length}, minmax(0, 1fr))` }}>
        {builderMethods.list().map((m) => {
          const Icon = m.icon;
          const here = m.id === selected.id;
          return (
            <button key={m.id} data-tour={`builder-method-${m.id}`} className={`method-card ${here ? "selected" : ""}`} onClick={() => (m.route ? navigate(m.route) : setMethod(m.id))} aria-pressed={here}>
              <span className="method-icon">
                <Icon size={20} />
              </span>
              <span className="method-name">{m.method}</span>
              <b>{m.label}</b>
              <span className="method-body">{m.body}</span>
              <span className="method-uses">{m.uses}</span>
              <span className="method-go">
                {m.route ? (
                  <>
                    Open <ArrowRight size={14} />
                  </>
                ) : here ? (
                  <>
                    <Check size={14} /> Selected
                  </>
                ) : (
                  <>
                    Choose <ArrowRight size={14} />
                  </>
                )}
              </span>
            </button>
          );
        })}
      </div>

      {selected.sources && Sources && (
        <>
          <h2 className="builder-h2">{selected.sources.title}</h2>
          <Sources />
        </>
      )}
    </div>
  );
}
