import { Suspense, useMemo } from "react";
import { BrainCircuit, Command as CommandIcon, GraduationCap, Home as HomeIcon } from "lucide-react";
import { experiments } from "./experiments";
import { navigate, useRoute } from "./router";
import { useCommands, useCommandStore } from "./commands";
import { CommandPalette } from "./CommandPalette";
import { ErrorBoundary } from "./ErrorBoundary";
import { Home } from "./Home";
import { Kbd, TooltipHost } from "../ui/controls";
import { useCompact } from "../ui/responsive";
import "../experiments";
import "../learn/catalog";
import { Coach } from "../learn/Coach";
import { lessons } from "../learn/lessons";
import { useLearn } from "../learn/store";

export default function App() {
  const route = useRoute();
  const active = experiments.has(route.path) ? experiments.get(route.path) : null;
  const list = useMemo(() => experiments.list(), []);
  const setPaletteOpen = useCommandStore((s) => s.setPaletteOpen);

  useCommands("shell", [
    { id: "go-home", label: "Home", group: "Navigate", icon: HomeIcon, run: () => navigate("") },
    ...list.map((e, i) => ({
      id: `go-${e.id}`,
      label: e.label,
      group: "Navigate",
      icon: e.icon,
      keys: `shift+${i + 1}`,
      run: () => navigate(e.id),
    })),
    ...lessons.list().map((l) => ({ id: `lesson-${l.id}`, label: `Lesson: ${l.label}`, group: "Learn", icon: GraduationCap, run: () => useLearn.getState().start(l.id) })),
  ]);

  const Page = active?.component;
  const compact = useCompact();

  return (
    <div className="shell">
      {compact ? (
        <header className="topbar compact">
          <a className="brand" href="#/" onClick={(e) => { e.preventDefault(); navigate(""); }}>
            <span className="brand-mark">
              <BrainCircuit size={16} strokeWidth={2.2} />
            </span>
            {active ? active.label : <>WebNN <small>Playground</small></>}
          </a>
          <div className="spacer" />
          <button className="icon-btn" aria-label="Commands" onClick={() => setPaletteOpen(true)}>
            <CommandIcon size={17} />
          </button>
        </header>
      ) : (
        <header className="topbar">
          <a className="brand" href="#/" onClick={(e) => { e.preventDefault(); navigate(""); }}>
            <span className="brand-mark">
              <BrainCircuit size={16} strokeWidth={2.2} />
            </span>
            WebNN <small>Playground</small>
          </a>
          <nav className="nav-tabs" aria-label="Experiments">
            {list.map((e) => {
              const Icon = e.icon;
              return (
                <button
                  key={e.id}
                  className={`nav-tab ${active?.id === e.id ? "active" : ""}`}
                  style={{ "--tab-accent": e.accent } as React.CSSProperties}
                  onClick={() => navigate(e.id)}
                >
                  <Icon size={15} />
                  <span className="nav-long">{e.label}</span>
                  <span className="nav-short">{e.shortLabel}</span>
                </button>
              );
            })}
          </nav>
          <div className="spacer" />
          <button className="palette-trigger" onClick={() => setPaletteOpen(true)}>
            <CommandIcon size={14} />
            Commands
            <Kbd keys="mod+k" />
          </button>
        </header>
      )}
      <main className="stage">
        <Suspense
          fallback={
            <div className="loading">
              <div className="spinner" />
            </div>
          }
        >
          <ErrorBoundary key={active?.id ?? "home"}>{Page ? <Page /> : <Home />}</ErrorBoundary>
        </Suspense>
      </main>
      {compact && (
        <nav className="bottom-nav" aria-label="Experiments">
          <button className={`bottom-tab ${!active ? "active" : ""}`} onClick={() => navigate("")}>
            <HomeIcon size={19} />
            Home
          </button>
          {list.map((e) => {
            const Icon = e.icon;
            return (
              <button
                key={e.id}
                className={`bottom-tab ${active?.id === e.id ? "active" : ""}`}
                style={{ "--tab-accent": e.accent } as React.CSSProperties}
                onClick={() => navigate(e.id)}
              >
                <Icon size={19} />
                {e.shortLabel}
              </button>
            );
          })}
        </nav>
      )}
      <Coach />
      <CommandPalette />
      <TooltipHost />
    </div>
  );
}
