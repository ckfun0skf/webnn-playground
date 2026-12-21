import { Suspense, useEffect, useState } from "react";
import { Check, ChevronDown, Clock, Hand, Play, RotateCcw, X } from "lucide-react";
import { experiments } from "../../app/experiments";
import { useRoute } from "../../app/router";
import { ErrorBoundary } from "../../app/ErrorBoundary";
import { allLessons, lessons, lessonsOf, tracks, type LessonDescriptor, type LessonStep } from "../../learn/lessons";
import { useLearn } from "../../learn/store";
import { useCompact } from "../../ui/responsive";
import { StageLesson } from "./StageView";
import { openLesson } from "./next";
import { PLAYERS } from "./players";
import "./page.css";

/*
 * Every subject and lesson in one place, and every lesson plays here: hands-on lessons on their
 * own page, guided ones inside their tool with the coach alongside. Nothing sends you elsewhere.
 */

export default function Learn() {
  const compact = useCompact();
  const route = useRoute();
  const completed = useLearn((s) => s.completed);
  const active = useLearn((s) => s.active);
  const [picking, setPicking] = useState(false);
  const all = allLessons();
  const asked = route.query.get("lesson");
  const lesson =
    asked && lessons.has(asked) ? lessons.get(asked) : active && lessons.has(active.id) ? lessons.get(active.id) : (all.find((l) => !completed.includes(l.id)) ?? all[0]);
  const track = tracks.get(lesson.track);
  const TrackIcon = track.icon;
  // A guided lesson, once started, plays its tool right here with the guide alongside.
  const hosting = !!lesson.load && active?.id === lesson.id;
  const Player = lesson.player ? PLAYERS[lesson.player] : null;

  useEffect(() => setPicking(false), [lesson.id]);
  // Opening another lesson leaves the one in progress.
  useEffect(() => {
    const a = useLearn.getState().active;
    if (a && a.id !== lesson.id) useLearn.getState().exit();
  }, [lesson.id]);

  const picker = (
    <button className="panel lesson-picker" onClick={() => setPicking(true)} style={{ "--track": track.color } as React.CSSProperties}>
      <span className="track-icon">
        <TrackIcon size={16} />
      </span>
      <span className="picker-text">
        <small>{track.method}</small>
        <b>{lesson.label}</b>
      </span>
      <ChevronDown size={16} />
    </button>
  );

  const sheet = picking && (
    <div className="picker-sheet" role="dialog" aria-label="Subjects and lessons">
      <div className="picker-scrim" onClick={() => setPicking(false)} />
      <div className="picker-panel">
        <div className="picker-head">
          <b>Subjects</b>
          <button className="icon-btn sm" aria-label="Close" onClick={() => setPicking(false)}>
            <X size={15} />
          </button>
        </div>
        <Subjects current={lesson.id} />
      </div>
    </div>
  );

  if (hosting) {
    const tool = experiments.has(lesson.experiment) ? experiments.get(lesson.experiment) : null;
    const Tool = tool?.component;
    return (
      <div className={`learn-page hosting ${compact ? "compact" : ""}`}>
        <div className="hosted-bar">
          {picker}
          <button className="btn ghost" onClick={() => useLearn.getState().exit()}>
            <X size={14} />
            Leave lesson
          </button>
        </div>
        <div className="hosted-tool">
          <Suspense
            fallback={
              <div className="loading">
                <div className="spinner" />
              </div>
            }
          >
            <ErrorBoundary>{Tool ? <Tool /> : null}</ErrorBoundary>
          </Suspense>
        </div>
        {sheet}
      </div>
    );
  }

  return (
    <div className={`learn-page ${compact ? "compact" : ""}`}>
      {compact ? picker : <Subjects current={lesson.id} />}
      {compact && sheet}
      <div className="learn-content">
        {Player ? (
          <Player key={lesson.id} lesson={lesson} compact={compact} />
        ) : lesson.stages ? (
          <StageLesson key={lesson.id} lesson={lesson} compact={compact} />
        ) : (
          <GuidedLesson key={lesson.id} lesson={lesson} />
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Subjects and their lessons                                           */
/* ------------------------------------------------------------------ */

function Subjects({ current }: { current: string }) {
  const completed = useLearn((s) => s.completed);
  return (
    <nav className="panel subjects" aria-label="Subjects">
      {tracks.list().map((t) => {
        const list = lessonsOf(t.id);
        if (!list.length) return null;
        const Icon = t.icon;
        const done = list.filter((l) => completed.includes(l.id)).length;
        return (
          <section key={t.id} className="subject" style={{ "--track": t.color } as React.CSSProperties}>
            <header className="subject-head">
              <span className="track-icon">
                <Icon size={15} />
              </span>
              <span className="subject-name">
                <b>{t.method}</b>
                <small>{t.summary}</small>
              </span>
              <span className={`subject-count ${done === list.length ? "all" : ""}`}>
                {done}/{list.length}
              </span>
            </header>
            {list.map((l, i) => {
              const isDone = completed.includes(l.id);
              return (
                <button key={l.id} className={`subject-lesson ${l.id === current ? "current" : ""} ${isDone ? "done" : ""}`} onClick={() => openLesson(l.id)} aria-current={l.id === current ? "page" : undefined}>
                  <span className="lesson-num">{isDone ? <Check size={11} strokeWidth={3} /> : i + 1}</span>
                  <span className="subject-lesson-text">
                    <b>{l.label}</b>
                    <small>{l.load ? `Guided, in ${experiments.has(l.experiment) ? experiments.get(l.experiment).label : l.experiment}` : "Hands-on"}</small>
                  </span>
                  <span className="lesson-min">{l.minutes} min</span>
                </button>
              );
            })}
          </section>
        );
      })}
    </nav>
  );
}

/* ------------------------------------------------------------------ */
/* A guided lesson: what it covers, then the coach in its tool          */
/* ------------------------------------------------------------------ */

function GuidedLesson({ lesson }: { lesson: LessonDescriptor }) {
  const [steps, setSteps] = useState<LessonStep[] | null>(null);
  const done = useLearn((s) => s.completed.includes(lesson.id));
  const track = tracks.get(lesson.track);
  const tool = experiments.has(lesson.experiment) ? experiments.get(lesson.experiment) : null;
  const Preview = tool?.preview;
  const ToolIcon = tool?.icon ?? Hand;

  useEffect(() => {
    lesson.load?.().then(setSteps, () => setSteps([]));
  }, [lesson]);

  return (
    <div className="guided">
      <section className="panel guided-card" style={{ "--track": track.color } as React.CSSProperties}>
        {Preview && (
          <div className="guided-preview">
            <Preview />
          </div>
        )}
        <div className="guided-body">
          <span className="chip guided-subject">{track.method}</span>
          <h2>{lesson.label}</h2>
          <p className="story-text">{lesson.summary}</p>
          <div className="guided-meta">
            <span>
              <Clock size={13} />
              {lesson.minutes} min
            </span>
            <span>
              <ToolIcon size={13} />
              In {tool?.label ?? lesson.experiment}, right here, with a guide at your side
            </span>
            {done && (
              <span className="guided-done">
                <Check size={13} strokeWidth={3} />
                Done
              </span>
            )}
          </div>
          {steps && steps.length > 0 && (
            <ol className="guided-steps">
              {steps.map((s, i) => (
                <li key={i}>
                  <span className="lesson-num">{i + 1}</span>
                  {s.title}
                </li>
              ))}
            </ol>
          )}
          <button className="btn primary guided-start" onClick={() => useLearn.getState().start(lesson.id)}>
            {done ? <RotateCcw size={15} /> : <Play size={15} fill="currentColor" />}
            {done ? "Do it again" : "Start lesson"}
          </button>
        </div>
      </section>
    </div>
  );
}
