import CodeMirror from "@uiw/react-codemirror";
import { javascript } from "@codemirror/lang-javascript";
import { oneDark } from "@codemirror/theme-one-dark";

const extensions = [javascript()];

/** JavaScript editor, split into its own chunk so the editor only loads when the code view opens. */
export default function CodeEditor({ value, onChange, readOnly = false }: { value: string; onChange?: (value: string) => void; readOnly?: boolean }) {
  return <CodeMirror value={value} height="100%" theme={oneDark} extensions={extensions} onChange={onChange} readOnly={readOnly} editable={!readOnly} basicSetup={{ foldGutter: false }} />;
}
