import { useEffect, type ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { create } from "zustand";

/*
 * One source of truth for the layout. Phones, portrait tablets and landscape phones get the compact
 * layout: one full-screen view at a time with a tab row, instead of the desktop grid.
 * The result is mirrored to <html data-layout> so CSS and components always agree.
 */

const COMPACT_QUERY = "(max-width: 900px), (pointer: coarse) and (max-height: 520px)";

const media = typeof window !== "undefined" && window.matchMedia ? window.matchMedia(COMPACT_QUERY) : null;

function apply(compact: boolean) {
  if (typeof document !== "undefined") document.documentElement.dataset.layout = compact ? "compact" : "wide";
}

const initial = media?.matches ?? false;
apply(initial);

const useLayoutStore = create<{ compact: boolean }>(() => ({ compact: initial }));

media?.addEventListener("change", (e) => {
  apply(e.matches);
  useLayoutStore.setState({ compact: e.matches });
});

/** True when the compact (phone) layout is active. */
export function useCompact(): boolean {
  return useLayoutStore((s) => s.compact);
}

/* ------------------------------------------------------------------ */
/* Compact sections                                                    */
/* ------------------------------------------------------------------ */

export interface CompactSection {
  id: string;
  label: string;
  icon: LucideIcon;
  /** Scrolls its content (settings) instead of filling the view (canvases). */
  scroll?: boolean;
  render: () => ReactNode;
}

/** Remembers the open section of each experiment while the app is open. */
const useSectionStore = create<{ open: Record<string, string>; set(page: string, id: string): void }>((set) => ({
  open: {},
  set: (page, id) => set((s) => ({ open: { ...s.open, [page]: id } })),
}));

/** Opens a section of a compact page from outside it (guided lessons). */
export function openCompactSection(page: string, id: string): void {
  useSectionStore.getState().set(page, id);
}

export function useCompactSection(page: string, fallback: string): [string, (id: string) => void] {
  const open = useSectionStore((s) => s.open[page]) ?? fallback;
  const set = useSectionStore((s) => s.set);
  return [open, (id) => set(page, id)];
}

/**
 * Phone layout of an experiment: a toolbar, a row of view tabs and one full-height view.
 * Only the open view is mounted, so hidden canvases cost nothing.
 */
export function CompactPage({ page, toolbar, sections, className = "" }: { page: string; toolbar: ReactNode; sections: CompactSection[]; className?: string }) {
  const [open, setOpen] = useCompactSection(page, sections[0].id);
  const active = sections.find((s) => s.id === open) ?? sections[0];

  useEffect(() => {
    // Scroll the active tab into view when it changes (the row can overflow on narrow phones).
    document.querySelector(`.view-tab[data-id="${active.id}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active.id]);

  return (
    <div className={`compact-page ${className}`}>
      {toolbar}
      <nav className="view-tabs" role="tablist">
        {sections.map((s) => {
          const Icon = s.icon;
          return (
            <button key={s.id} data-id={s.id} role="tab" aria-label={s.label} aria-selected={s.id === active.id} className={`view-tab ${s.id === active.id ? "active" : ""}`} onClick={() => setOpen(s.id)}>
              <Icon size={15} />
              <span className="view-tab-label">{s.label}</span>
            </button>
          );
        })}
      </nav>
      <div key={active.id} className={`compact-view ${active.scroll ? "scroll" : "fill"}`} role="tabpanel">
        {active.render()}
      </div>
    </div>
  );
}
