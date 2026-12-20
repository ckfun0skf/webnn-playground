import { useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowRight, Check, ChevronDown, ChevronUp, GraduationCap, PartyPopper, X } from "lucide-react";
import { navigate, useRoute } from "../app/router";
import { experiments } from "../app/experiments";
import { openCompactSection, useCompact } from "../ui/responsive";
import { lessons, lessonsOf, tracks, type LessonDescriptor, type LessonStep } from "./lessons";
import { useLearn } from "./store";
import "./learn.css";

/** The lesson to suggest after this one: next in its track, else the first unfinished one. */
export function nextLesson(id: string, completed: string[]): LessonDescriptor | null {
  const all = tracks.list().flatMap((t) => lessonsOf(t.id));
  const i = all.findIndex((l) => l.id === id);
  return all.slice(i + 1).find((l) => !completed.includes(l.id)) ?? all.find((l) => l.id !== id && !completed.includes(l.id)) ?? null;
}

/** Live screen rectangle of the element tagged `data-tour={target}`. */
function useTargetRect(target: string | undefined): DOMRect | null {
  const [rect, setRect] = useState<DOMRect | null>(null);
  useEffect(() => {
    setRect(null);
    if (!target) return;
    let raf = 0;
    let scrolled = false;
    const loop = () => {
      const el = document.querySelector<HTMLElement>(`[data-tour="${target}"]`);
      const r = el?.getBoundingClientRect() ?? null;
      if (el && r && r.width > 0 && !scrolled) {
        scrolled = true;
        el.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" });
      }
      setRect((prev) => (prev && r && prev.x === r.x && prev.y === r.y && prev.width === r.width && prev.height === r.height ? prev : r && r.width > 0 ? r : null));
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [target]);
  return rect;
}

function CoachCard({ lesson, step }: { lesson: LessonDescriptor; step: number }) {
  const [steps, setSteps] = useState<LessonStep[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [complete, setComplete] = useState(false);
  const [done, setDone] = useState(false);
  const route = useRoute();
  const compact = useCompact();
  const { go, finish, exit, start, minimized, setMinimized, completed } = useLearn();
  const track = tracks.get(lesson.track);
  const s = steps?.[step];
  const where = s?.experiment ?? lesson.experiment;
  const away = route.path !== where;
  const rect = useTargetRect(!away && !minimized ? s?.target : undefined);
  const card = useRef<HTMLDivElement>(null);

  useEffect(() => {
    lesson.load().then(setSteps, () => setFailed(true));
  }, [lesson]);

  // Opening a step takes the learner to the right place and prepares it.
  useEffect(() => {
    if (!s) return;
    if (currentPath() !== where) navigate(where);
    s.enter?.();
    if (s.view) openCompactSection(s.view.page, s.view.section);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s]);

  useEffect(() => {
    setDone(false);
    if (!s?.done) return;
    const check = () => {
      try {
        if (s.done!()) setDone(true);
      } catch {
        /* the experiment is not ready yet */
      }
    };
    check();
    const id = setInterval(check, 300);
    return () => clearInterval(id);
  }, [s]);

  const next = nextLesson(lesson.id, completed);

  if (minimized) {
    return (
      <button className="coach-pill" onClick={() => setMinimized(false)}>
        <GraduationCap size={15} />
        <span>{lesson.label}</span>
        {steps && (
          <span className="mono muted">
            {step + 1}/{steps.length}
          </span>
        )}
        {s?.task && done && <Check size={14} className="coach-ok" />}
        <ChevronUp size={14} />
      </button>
    );
  }

  // Keep the card out of the spotlight's way on wide screens.
  const side = !compact && rect && rect.right > window.innerWidth * 0.62 && rect.bottom > window.innerHeight * 0.45 ? "left" : "right";
  const hasTask = !!s?.task;
  const last = steps ? step === steps.length - 1 : false;

  return (
    <>
      {rect && <div className="spotlight" style={{ left: rect.left - 6, top: rect.top - 6, width: rect.width + 12, height: rect.height + 12 }} />}
      <div ref={card} className={`coach ${side} ${compact ? "compact" : ""}`} role="dialog" aria-label={`Lesson: ${lesson.label}`} style={{ "--track": track.color } as React.CSSProperties}>
        <header className="coach-head">
          <span className="coach-track">
            <track.icon size={13} />
            {track.method}
          </span>
          <div className="spacer" />
          <button className="icon-btn sm" aria-label="Minimize lesson" onClick={() => setMinimized(true)}>
            <ChevronDown size={15} />
          </button>
          <button className="icon-btn sm" aria-label="Close lesson" onClick={exit}>
            <X size={15} />
          </button>
        </header>

        {failed ? (
          <div className="coach-body">
            <p>This lesson could not load. Check your connection, then try again.</p>
          </div>
        ) : !steps || !s ? (
          <div className="coach-body">
            <div className="spinner" />
          </div>
        ) : complete ? (
          <div className="coach-body coach-complete">
            <PartyPopper size={26} />
            <b>Lesson complete</b>
            <p>
              You finished <i>{lesson.label}</i>.
            </p>
            <div className="coach-actions">
              <button className="btn ghost" onClick={finish}>
                Close
              </button>
              {next && (
                <button
                  className="btn primary"
                  onClick={() => {
                    finish();
                    start(next.id);
                  }}
                >
                  Next: {next.label}
                  <ArrowRight size={14} />
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="coach-body" key={step}>
            <div className="coach-meta">
              <b className="coach-lesson">{lesson.label}</b>
              <div className="coach-dots" aria-label={`Step ${step + 1} of ${steps.length}`}>
                {steps.map((_, i) => (
                  <i key={i} className={i < step ? "past" : i === step ? "now" : ""} />
                ))}
              </div>
            </div>
            <h3>{s.title}</h3>
            <div className="coach-text">{s.body}</div>
            {hasTask && (
              <div className={`coach-task ${done ? "done" : ""}`}>
                <span className="coach-check">{done && <Check size={12} strokeWidth={3} />}</span>
                {s.task}
              </div>
            )}
            {away && (
              <button className="btn sm coach-return" onClick={() => navigate(where)}>
                Back to {experiments.has(where) ? experiments.get(where).label : "the lesson"}
              </button>
            )}
            <div className="coach-actions">
              {step > 0 && (
                <button className="btn ghost" onClick={() => go(step - 1)}>
                  <ArrowLeft size={14} />
                  Back
                </button>
              )}
              <div className="spacer" />
              {hasTask && !done ? (
                <button className="btn ghost coach-skip" onClick={() => (last ? setComplete(true) : go(step + 1))}>
                  Skip
                </button>
              ) : (
                <button className="btn primary" onClick={() => (last ? setComplete(true) : go(step + 1))}>
                  {last ? "Finish" : "Next"}
                  <ArrowRight size={14} />
                </button>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}

/** Current route path, read outside React's render cycle. */
function currentPath(): string {
  return window.location.hash.replace(/^#\/?/, "").split("?")[0];
}

export function Coach() {
  const active = useLearn((s) => s.active);
  if (!active || !lessons.has(active.id)) return null;
  return <CoachCard key={active.id} lesson={lessons.get(active.id)} step={active.step} />;
}
