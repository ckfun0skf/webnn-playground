import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { navigate } from "../app/router";
import { Registry, type Descriptor } from "../core/registry";
import { useLearn } from "./store";

/**
 * Guided lessons. A track is one way machines learn (a methodology); a lesson walks through
 * one idea inside an experiment, step by step. Lesson content lives next to its experiment
 * and loads lazily; this module only holds the catalog. To add a lesson: write its steps,
 * then register it in `learn/catalog.ts`.
 */

export interface LessonStep {
  title: string;
  body: ReactNode;
  /** `data-tour` value of the element to spotlight. */
  target?: string;
  /** Phone layout: the experiment view to open, e.g. `{ page: "lab", section: "output" }`. */
  view?: { page: string; section: string };
  /** What the learner should do now, as a short instruction. */
  task?: string;
  /** Polled while the step is open; true once the task is done. */
  done?: () => boolean;
  /** Prepares the experiment when the step opens (load data, set a value, ...). */
  enter?: () => void;
}

export interface TrackDescriptor extends Descriptor {
  /** The methodology's name, e.g. "Supervised learning". */
  method: string;
  summary: string;
  icon: LucideIcon;
  color: string;
}

export interface LessonDescriptor extends Descriptor {
  track: string;
  summary: string;
  minutes: number;
  experiment: string;
  /** A guided lesson: steps the coach walks through inside `experiment`, hosted on the Learn page. */
  load?: () => Promise<LessonStep[]>;
  /** A hands-on lesson on the Learn page: the stages (`experiments/learn/stages.tsx`) it plays. */
  stages?: string[];
  /** A hands-on lesson with a page of its own on the Learn page (`experiments/learn/players.ts`). */
  player?: string;
}

export const tracks = new Registry<TrackDescriptor>("track");
export const lessons = new Registry<LessonDescriptor>("lesson");

export const lessonsOf = (track: string) => lessons.list((l) => l.track === track);

/** Open a lesson on the Learn page; a guided one starts its guide right away. */
export function beginLesson(id: string): void {
  const lesson = lessons.get(id);
  if (lesson.load) useLearn.getState().start(id);
  else useLearn.getState().exit();
  navigate(`learn?lesson=${id}`);
}

/** Every lesson in path order: subject by subject. */
export const allLessons = () => tracks.list().flatMap((t) => lessonsOf(t.id));

/** The lesson after this one in the path, whether or not it's done; null after the last. */
export function nextLesson(id: string): LessonDescriptor | null {
  const all = allLessons();
  const i = all.findIndex((l) => l.id === id);
  return i >= 0 && i + 1 < all.length ? all[i + 1] : null;
}
