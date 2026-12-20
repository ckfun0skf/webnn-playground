import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { Registry, type Descriptor } from "../core/registry";

/**
 * Guided lessons. A track is one way machines learn (a methodology); a lesson walks through
 * one idea inside an experiment, step by step. Lesson content lives next to its experiment
 * and loads lazily; this module only holds the catalog. To add a lesson: write its steps,
 * then register it in `learn/catalog.ts`.
 */

export interface LessonStep {
  title: string;
  body: ReactNode;
  /** Experiment (route) this step happens in; defaults to the lesson's. */
  experiment?: string;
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
  load: () => Promise<LessonStep[]>;
}

export const tracks = new Registry<TrackDescriptor>("track");
export const lessons = new Registry<LessonDescriptor>("lesson");

export const lessonsOf = (track: string) => lessons.list((l) => l.track === track);
