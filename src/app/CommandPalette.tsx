import { useEffect, useMemo, useRef, useState } from "react";
import { allCommands, matchesKeys, useCommandStore, type Command } from "./commands";
import { Kbd } from "../ui/controls";

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable || !!el.closest?.(".cm-editor");
}

/** Global keyboard dispatcher + ⌘K palette. */
export function CommandPalette() {
  const { sources, paletteOpen, setPaletteOpen } = useCommandStore();
  const commands = useMemo(() => allCommands(sources), [sources]);
  const [query, setQuery] = useState("");
  const [focus, setFocus] = useState(0);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen(!useCommandStore.getState().paletteOpen);
        return;
      }
      if (useCommandStore.getState().paletteOpen || isTyping(e.target) || e.repeat) return;
      const cmd = allCommands(useCommandStore.getState().sources).find((c) => c.keys && matchesKeys(e, c.keys));
      if (cmd) {
        e.preventDefault();
        cmd.run();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setPaletteOpen]);

  useEffect(() => {
    if (paletteOpen) {
      setQuery("");
      setFocus(0);
      // On touch screens, opening the keyboard would hide most of the list.
      if (!window.matchMedia("(hover: none)").matches) requestAnimationFrame(() => input.current?.focus());
    }
  }, [paletteOpen]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return commands;
    return commands
      .map((c) => {
        const hay = `${c.group} ${c.label}`.toLowerCase();
        let score = hay.includes(q) ? 2 : 0;
        if (!score) {
          let i = 0;
          for (const ch of hay) if (ch === q[i]) i += 1;
          score = i === q.length ? 1 : 0;
        }
        return { c, score };
      })
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .map((x) => x.c);
  }, [commands, query]);

  if (!paletteOpen) return null;

  const run = (c: Command) => {
    setPaletteOpen(false);
    c.run();
  };

  const groups: [string, Command[]][] = [];
  for (const c of filtered) {
    const g = groups.find(([name]) => name === c.group);
    if (g) g[1].push(c);
    else groups.push([c.group, [c]]);
  }
  let index = -1;

  return (
    <div className="palette-backdrop" onMouseDown={() => setPaletteOpen(false)}>
      <div className="palette" onMouseDown={(e) => e.stopPropagation()}>
        <input
          ref={input}
          value={query}
          placeholder="Type a command…"
          onChange={(e) => {
            setQuery(e.target.value);
            setFocus(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "Escape") setPaletteOpen(false);
            else if (e.key === "ArrowDown") {
              e.preventDefault();
              setFocus((f) => Math.min(filtered.length - 1, f + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setFocus((f) => Math.max(0, f - 1));
            } else if (e.key === "Enter" && filtered[focus]) run(groups.flatMap(([, cs]) => cs)[focus]);
          }}
        />
        <div className="palette-list">
          {groups.length === 0 && <div className="palette-empty">No matching commands</div>}
          {groups.map(([name, cs]) => (
            <div key={name}>
              <div className="palette-group">{name}</div>
              {cs.map((c) => {
                index += 1;
                const i = index;
                const Icon = c.icon;
                return (
                  <button key={c.id} className={`palette-item ${i === focus ? "focused" : ""}`} onMouseEnter={() => setFocus(i)} onClick={() => run(c)}>
                    {Icon && <Icon size={15} />}
                    {c.label}
                    {c.keys && <Kbd keys={c.keys} />}
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
