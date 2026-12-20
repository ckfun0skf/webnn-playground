import { Component, type ReactNode } from "react";
import { RotateCcw, TriangleAlert } from "lucide-react";

/** Keeps a failed experiment (a crash or a chunk that could not load) from blanking the whole app. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const offline = /fetch|dynamically imported module|Loading chunk/i.test(error.message);
    return (
      <div className="crash">
        <TriangleAlert size={28} />
        <h2>{offline ? "This experiment could not load" : "Something went wrong"}</h2>
        <p className="muted">{offline ? "Check your connection, then reload." : error.message}</p>
        <button className="btn" onClick={() => location.reload()}>
          <RotateCcw size={14} /> Reload
        </button>
      </div>
    );
  }
}
