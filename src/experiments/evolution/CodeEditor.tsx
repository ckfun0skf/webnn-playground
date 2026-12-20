import CodeMirror from "@uiw/react-codemirror";
import { javascript } from "@codemirror/lang-javascript";
import { oneDark } from "@codemirror/theme-one-dark";

const extensions = [javascript()];

/** JavaScript editor, split into its own chunk so the editor only loads when the code view opens. */
export default function CodeEditor({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return <CodeMirror value={value} height="100%" theme={oneDark} extensions={extensions} onChange={onChange} basicSetup={{ foldGutter: false }} />;
}
