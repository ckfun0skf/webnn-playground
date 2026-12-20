import { useEffect, useMemo, useState } from "react";
import { tokenizers, type Tokenizer } from "../../../data/text";
import { Slider, tipProps } from "../../../ui/controls";
import { hash, useGpt } from "./store";

/** Visible form of a token: spaces as ·, line breaks as ↵. */
export const showToken = (t: string) => t.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥") || "∅";

/** Stable hue per token id, so the same token always gets the same color. */
export const tokenHue = (id: number) => (id * 137.508) % 360;

/** Builds the tokenizer for the current text and settings, off the typing path. */
export function useTokenizer(): { tokenizer: Tokenizer | null; building: boolean } {
  const { text, tokenizer: spec } = useGpt();
  const [state, setState] = useState<{ key: string; tokenizer: Tokenizer } | null>(null);
  const key = useMemo(() => `${spec.id}:${spec.vocabSize}:${hash(text)}`, [spec.id, spec.vocabSize, text]);
  useEffect(() => {
    if (state?.key === key || !text) return;
    const id = setTimeout(() => setState({ key, tokenizer: tokenizers.get(spec.id).build(text, { vocabSize: spec.vocabSize }) }), 120);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  return { tokenizer: state?.tokenizer ?? null, building: state?.key !== key };
}

export function TokenChips({ tokenizer, text, highlight, limit = 400 }: { tokenizer: Tokenizer; text: string; highlight?: number | null; limit?: number }) {
  const ids = useMemo(() => Array.from(tokenizer.encode(text)).slice(0, limit), [tokenizer, text, limit]);
  return (
    <div className="token-flow">
      {ids.map((id, i) => {
        const t = tokenizer.vocab[id];
        return (
          <span key={i} className={`tok ${highlight === id ? "hl" : ""} ${t === "\n" ? "nl" : ""}`} style={{ "--h": tokenHue(id) } as React.CSSProperties}>
            {showToken(t)}
          </span>
        );
      })}
    </div>
  );
}

export function TokenizerStep() {
  const { text, tokenizer: spec, setTokenizer } = useGpt();
  const { tokenizer, building } = useTokenizer();
  const [tryText, setTryText] = useState("Twinkle, twinkle, little star");
  const [focus, setFocus] = useState<number | null>(null);
  const desc = tokenizers.get(spec.id);
  const stats = useMemo(() => {
    if (!tokenizer) return null;
    const n = tokenizer.encode(text).length;
    return { tokens: n, perToken: text.length / Math.max(1, n) };
  }, [tokenizer, text]);

  return (
    <div className="tokenizer-step">
      <div className="method-grid tokenizer-kinds" role="radiogroup" data-tour="gpt-tokenizer-kind">
        {tokenizers.list().map((t) => (
          <button key={t.id} role="radio" aria-checked={t.id === spec.id} className={`method-card ${t.id === spec.id ? "selected" : ""}`} onClick={() => setTokenizer({ id: t.id })}>
            <b>{t.label}</b>
            <span className="method-body">{t.hint}</span>
          </button>
        ))}
      </div>

      {desc.sized && (
        <div className="panel tokenizer-size">
          <Slider
            label="Vocabulary size"
            value={spec.vocabSize}
            min={64}
            max={2048}
            log
            onChange={(v) => setTokenizer({ vocabSize: Math.round(v) })}
            format={(v) => String(Math.round(v))}
            hint="How many different tokens it may learn. Bigger means shorter sequences but more to learn per token."
          />
        </div>
      )}

      <div className="tokenizer-stats">
        <div className="train-stat">
          <span>Vocabulary</span>
          <b className="mono">{tokenizer ? tokenizer.vocab.length.toLocaleString() : "…"}</b>
        </div>
        <div className="train-stat test">
          <span>Your text in tokens</span>
          <b className="mono">{stats ? stats.tokens.toLocaleString() : "…"}</b>
        </div>
        <div className="train-stat">
          <span>Characters per token</span>
          <b className="mono">{stats ? stats.perToken.toFixed(2) : "…"}</b>
        </div>
      </div>

      <div className={`panel tokenizer-view ${building ? "building" : ""}`}>
        <header className="panel-head">
          <div className="panel-title">How your text is split</div>
        </header>
        <div className="panel-body">{tokenizer && <TokenChips tokenizer={tokenizer} text={text.slice(0, 1200)} highlight={focus} />}</div>
      </div>

      <div className="tokenizer-cols">
        <div className="panel">
          <header className="panel-head">
            <div className="panel-title">{tokenizer?.merges ? "Merges it learned, in order" : "Vocabulary"}</div>
          </header>
          <div className="panel-body vocab-list">
            {tokenizer?.merges
              ? tokenizer.merges.slice(0, 120).map(([a, b], i) => {
                  const id = tokenizer.vocab.indexOf(a + b);
                  return (
                    <button key={i} className="merge" onClick={() => setFocus(focus === id ? null : id)} {...tipProps(`Merge #${i + 1}`)}>
                      <span className="tok" style={{ "--h": tokenHue(tokenizer.vocab.indexOf(a)) } as React.CSSProperties}>{showToken(a)}</span>+
                      <span className="tok" style={{ "--h": tokenHue(tokenizer.vocab.indexOf(b)) } as React.CSSProperties}>{showToken(b)}</span>→
                      <span className={`tok ${focus === id ? "hl" : ""}`} style={{ "--h": tokenHue(id) } as React.CSSProperties}>{showToken(a + b)}</span>
                    </button>
                  );
                })
              : tokenizer?.vocab.slice(0, 300).map((t, id) => (
                  <button key={id} className={`tok ${focus === id ? "hl" : ""}`} style={{ "--h": tokenHue(id) } as React.CSSProperties} onClick={() => setFocus(focus === id ? null : id)}>
                    {showToken(t)}
                  </button>
                ))}
          </div>
        </div>
        <div className="panel">
          <header className="panel-head">
            <div className="panel-title">Try it</div>
          </header>
          <div className="panel-body try-tokens">
            <input className="text-input" value={tryText} onChange={(e) => setTryText(e.target.value)} aria-label="Text to tokenize" />
            {tokenizer && (
              <>
                <TokenChips tokenizer={tokenizer} text={tryText} />
                <div className="token-ids mono muted">{Array.from(tokenizer.encode(tryText)).join(" ")}</div>
                <p className="muted small">The network never sees letters — only these numbers. Characters missing from your text are dropped.</p>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
