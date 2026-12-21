import { useSyncExternalStore } from "react";

/** Hash routing — works on GitHub Pages without server rewrites. Route: `#/<experiment>?<query>`. */
export interface Route {
  path: string;
  query: URLSearchParams;
}

/** Pages that moved: old links still land in the right place. */
const MOVED: Record<string, string> = { basics: "learn" };

function parse(): Route {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  return { path: MOVED[path] ?? path, query: new URLSearchParams(query) };
}

let current = parse();
const listeners = new Set<() => void>();
window.addEventListener("hashchange", () => {
  current = parse();
  listeners.forEach((l) => l());
});

export function useRoute(): Route {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => current,
  );
}

export function navigate(path: string): void {
  window.location.hash = `/${path}`;
}

/** Replace the query part of the current route without adding history. */
export function replaceQuery(query: URLSearchParams): void {
  const q = query.toString();
  const url = `#/${current.path}${q ? `?${q}` : ""}`;
  history.replaceState(null, "", url);
  current = parse();
}
