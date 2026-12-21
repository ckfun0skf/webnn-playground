import type { ComponentType } from "react";
import type { LessonDescriptor } from "../../learn/lessons";
import { BackpropLesson } from "./BackpropLesson";

/**
 * Hands-on lessons with a page of their own, by the name a lesson gives as `player`. Lessons
 * made of fitting stages use `StageLesson` instead; to add a new kind of lesson, add it here.
 */
export const PLAYERS: Record<string, ComponentType<{ lesson: LessonDescriptor; compact: boolean }>> = {
  backprop: BackpropLesson,
};
