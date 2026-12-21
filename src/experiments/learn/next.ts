import { navigate } from "../../app/router";
import { nextLesson } from "../../learn/lessons";

/** What a finished lesson offers next: always the next lesson in the path, until the last one. */
export interface NextMove {
  /** The full label, in the outcome. */
  label: string;
  /** The short one, in place of the main button. */
  short: string;
  go: () => void;
}

export const openLesson = (id: string) => navigate(`learn?lesson=${id}`);

export function useLessonNext(id: string): NextMove | null {
  const following = nextLesson(id);
  return following ? { label: `Next lesson: ${following.label}`, short: "Next lesson", go: () => openLesson(following.id) } : null;
}
