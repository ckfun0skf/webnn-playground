import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Code2, FileText, FileUp, PenLine, Table2 } from "lucide-react";
import { tableToText } from "../../../data/generator";
import { SaveButton } from "../../../library/SaveButton";
import { useGenerator } from "../GeneratorDialog";
import { LibraryPicks } from "../LibraryPicks";
import { textAsset } from "../library";
import { useBuilder } from "../store";
import { corpora } from "../../../data/text";
import { pretokenize } from "../../../data/tokenize";
import { MAX_TEXT, MIN_TEXT, useGpt } from "./store";

export function textIssue(text: string): string | null {
  if (text.length < MIN_TEXT) return `Add more text: at least ${MIN_TEXT} characters (now ${text.length}).`;
  return null;
}

function useTextFile(onText: (name: string, text: string) => void) {
  const ref = useRef<HTMLInputElement>(null);
  const input = (
    <input
      ref={ref}
      type="file"
      accept=".txt,.md,.csv,.json,.js,.ts,.py,.html,text/*"
      hidden
      onChange={async (e) => {
        const f = e.target.files?.[0];
        e.target.value = "";
        if (f) onText(f.name.replace(/\.[^.]+$/, ""), await f.text());
      }}
    />
  );
  return { open: () => ref.current?.click(), input };
}

/** Starting points: built-in texts, a file, or your own writing. */
export function TextSources() {
  const { text, textName, setText, setStep } = useGpt();
  const file = useTextFile(setText);
  const table = useBuilder((s) => s.table);
  const tableName = useBuilder((s) => s.name);
  return (
    <>
    <div className="source-grid">
      {text && (
        <button className="source-card resume" onClick={() => setStep("text")}>
          <FileText size={18} />
          <b>Continue with {textName || "your text"}</b>
          <span>{text.length.toLocaleString()} characters</span>
        </button>
      )}
      {corpora.list().map((c) => (
        <button key={c.id} data-tour={`gpt-corpus-${c.id}`} className="source-card" onClick={() => setText(c.label, c.generate())}>
          <span className="source-kind category">Text</span>
          <b>{c.label}</b>
          <span>{c.hint}</span>
        </button>
      ))}
      <button className="source-card" onClick={file.open}>
        <FileUp size={18} />
        <b>Import a text file</b>
        <span>Stories, songs, code, chat logs — any plain text.</span>
      </button>
      <button className="source-card" onClick={() => useGenerator.getState().show()}>
        <Code2 size={18} />
        <b>Write code</b>
        <span>A function writes the text, or makes examples to learn from.</span>
      </button>
      {table && table.rows.length > 0 && (
        <button className="source-card" onClick={() => setText(tableName || "My examples", tableToText(table))}>
          <Table2 size={18} />
          <b>Your examples: {tableName || "table"}</b>
          <span>One line per example, inputs → answer. Predicting the next token is answering.</span>
        </button>
      )}
      <button className="source-card" onClick={() => setText("My text", "")}>
        <PenLine size={18} />
        <b>Write or paste</b>
        <span>Start from an empty page.</span>
      </button>
      {file.input}
    </div>
    <LibraryPicks method="language" />
    </>
  );
}

export function TextStep() {
  const { text, textName, setText } = useGpt();
  const [draft, setDraft] = useState(text);
  const file = useTextFile(setText);
  const stats = useMemo(() => ({ chars: draft.length, distinct: new Set(draft).size, words: pretokenize(draft).filter((w) => /\p{L}/u.test(w)).length }), [draft]);
  const issue = textIssue(draft);
  // Save while typing (debounced); pick up text that arrives from an import.
  useEffect(() => {
    if (draft === text) return;
    const id = setTimeout(() => setText(textName || "My text", draft), 300);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft]);
  useEffect(() => setDraft((d) => (d === text ? d : text)), [text]);

  return (
    <div className="gpt-text">
      <div className="examples-bar">
        <span className="task-line muted">
          <b className="mono">{stats.chars.toLocaleString()}</b> characters · <b className="mono">{stats.distinct}</b> different · <b className="mono">{stats.words.toLocaleString()}</b> words
        </span>
        <div className="examples-actions">
          <button className="btn sm" onClick={file.open}>
            <FileUp size={14} />
            Import text
          </button>
          <SaveButton key={text.length} label="Save" tip="Save this text to your library" make={() => textAsset(textName, text)} />
        </div>
      </div>
      {issue && (
        <ul className="issues">
          <li className="error">
            <AlertTriangle size={14} />
            {issue}
          </li>
        </ul>
      )}
      {draft.length >= MAX_TEXT && (
        <ul className="issues">
          <li className="warning">
            <AlertTriangle size={14} />
            Only the first {MAX_TEXT.toLocaleString()} characters are used.
          </li>
        </ul>
      )}
      <textarea
        className="corpus-editor mono"
        data-tour="gpt-text"
        value={draft}
        spellCheck={false}
        placeholder="Paste or type the text the network should learn to write like…"
        onChange={(e) => setDraft(e.target.value)}
      />
      {file.input}
    </div>
  );
}
