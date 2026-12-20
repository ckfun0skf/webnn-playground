import { Suspense, useMemo } from "react";
import { BrainCircuit, Command as CommandIcon, Home as HomeIcon } from "lucide-react";
import { experiments } from "./experiments";
import { navigate, useRoute } from "./router";
import { useCommands, useCommandStore } from "./commands";
import { CommandPalette } from "./CommandPalette";
import { Home } from "./Home";
import { Kbd, TooltipHost } from "../ui/controls";
import "../experiments";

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
  ]);

  const Page = active?.component;

  return (
    <div className="shell">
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
                {e.label}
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
      <main className="stage">
        <Suspense
          fallback={
            <div className="loading">
              <div className="spinner" />
            </div>
          }
        >
          {Page ? <Page key={active!.id} /> : <Home />}
        </Suspense>
      </main>
      <CommandPalette />
      <TooltipHost />
    </div>
  );
}
