import { ArrowLeft, ArrowRight, Check, Flag } from "lucide-react";
import { useCommands } from "../../app/commands";
import { useCompact } from "../../ui/responsive";
import { builderMethods, useWizard, type BuilderMethod, type FlowStep } from "./methods";
import { GoalStep } from "./steps/GoalStep";
import { GeneratorDialog } from "./GeneratorDialog";
import "./index";
import "./builder.css";

const GOAL: FlowStep = {
  id: "goal",
  label: "Goal",
  icon: Flag,
  title: "What should your network learn?",
  guide: "A neural network learns a skill from experience. Pick how it should learn, then where its experience comes from.",
  render: () => <GoalStep />,
};

/** One method's wizard: the shared Goal step, then the method's own steps. */
function Wizard({ method }: { method: BuilderMethod }) {
  const flow = method.useFlow!();
  const compact = useCompact();
  const steps = [GOAL, ...flow.steps];
  const open: Record<string, boolean> = { goal: true, ...flow.open };
  const index = Math.max(0, steps.findIndex((s) => s.id === flow.step));
  const current = steps[index];
  const next = steps[index + 1];
  const prev = steps[index - 1];

  useCommands("builder", [
    ...(next && open[next.id] ? [{ id: "builder-next", label: `Next step: ${next.label}`, group: "Model Builder", icon: ArrowRight, run: () => flow.setStep(next.id) }] : []),
    ...(prev ? [{ id: "builder-back", label: `Previous step: ${prev.label}`, group: "Model Builder", icon: ArrowLeft, run: () => flow.setStep(prev.id) }] : []),
  ]);

  return (
    <div className={`builder ${compact ? "compact" : ""}`}>
      <nav className="stepper" aria-label="Steps">
        {steps.map((s, i) => {
          const done = i < index && open[s.id];
          return (
            <button key={s.id} data-tour={`builder-step-${s.id}`} className={`stepper-item ${s.id === current.id ? "active" : ""} ${done ? "done" : ""}`} disabled={!open[s.id]} aria-current={s.id === current.id ? "step" : undefined} onClick={() => flow.setStep(s.id)}>
              <span className="stepper-dot">{done ? <Check size={13} strokeWidth={3} /> : i + 1}</span>
              <span className="stepper-label">{s.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="builder-scroll">
        <div className="builder-body">
          <div className="builder-main" key={current.id}>
            <h1 className="builder-title">{current.title}</h1>
            {compact && <div className="builder-guide inline">{current.guide}</div>}
            {current.render()}
          </div>
          {!compact && (
            <aside className="builder-guide">
              <div className="guide-kicker">
                Step {index + 1} of {steps.length}
              </div>
              {typeof current.guide === "string" ? <p>{current.guide}</p> : current.guide}
            </aside>
          )}
        </div>
      </div>

      {current.id !== "goal" && (
        <footer className="builder-foot">
          {prev && (
            <button className="btn ghost" onClick={() => flow.setStep(prev.id)}>
              <ArrowLeft size={15} />
              Back
            </button>
          )}
          <div className="spacer" />
          {next && !open[next.id] && flow.blocker && <span className="foot-blocker">{flow.blocker}</span>}
          {next && (
            <button className="btn primary" data-tour="builder-next" disabled={!open[next.id]} onClick={() => flow.setStep(next.id)}>
              {current.next}
              <ArrowRight size={15} />
            </button>
          )}
        </footer>
      )}
    </div>
  );
}

export default function ModelBuilder() {
  const id = useWizard((s) => s.method);
  const method = builderMethods.list((m) => !!m.useFlow).find((m) => m.id === id) ?? builderMethods.get("supervised");
  // Keyed so switching methods mounts a fresh wizard with that method's hooks.
  return (
    <>
      <Wizard key={method.id} method={method} />
      <GeneratorDialog />
    </>
  );
}
