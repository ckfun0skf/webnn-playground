import { useEffect, useRef } from "react";
import { ArrowRight } from "lucide-react";
import { experiments } from "./experiments";
import { navigate } from "./router";
import { setupCanvas } from "../ui/canvas";
import "./home.css";

/** Animated layered network with signals pulsing along the edges. */
function NeuralBackdrop() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    let raf = 0;
    const layers = [5, 8, 10, 8, 6, 3];
    const pulses: { l: number; a: number; b: number; t: number; speed: number; hue: number }[] = [];
    const draw = (time: number) => {
      const W = canvas.clientWidth;
      const H = canvas.clientHeight;
      const ctx = setupCanvas(canvas, W, H);
      const nodes = layers.map((n, l) =>
        Array.from({ length: n }, (_, i) => ({
          x: W * 0.08 + (l / (layers.length - 1)) * W * 0.84,
          y: H / 2 + (i - (n - 1) / 2) * Math.min(56, (H * 0.8) / n) + Math.sin(time / 1400 + l + i) * 4,
        })),
      );
      ctx.lineWidth = 1;
      for (let l = 0; l < layers.length - 1; l += 1)
        for (const a of nodes[l])
          for (const b of nodes[l + 1]) {
            ctx.strokeStyle = "rgba(139,123,255,0.06)";
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
          }
      if (pulses.length < 70 && Math.random() < 0.5) {
        const l = Math.floor(Math.random() * (layers.length - 1));
        pulses.push({ l, a: Math.floor(Math.random() * layers[l]), b: Math.floor(Math.random() * layers[l + 1]), t: 0, speed: 0.006 + Math.random() * 0.01, hue: Math.random() });
      }
      for (let i = pulses.length - 1; i >= 0; i -= 1) {
        const p = pulses[i];
        p.t += p.speed;
        if (p.t >= 1) {
          pulses.splice(i, 1);
          continue;
        }
        const a = nodes[p.l][p.a];
        const b = nodes[p.l + 1][p.b];
        const x = a.x + (b.x - a.x) * p.t;
        const y = a.y + (b.y - a.y) * p.t;
        const color = p.hue < 0.5 ? "139,123,255" : "34,211,238";
        const g = ctx.createLinearGradient(a.x + (b.x - a.x) * Math.max(0, p.t - 0.15), a.y + (b.y - a.y) * Math.max(0, p.t - 0.15), x, y);
        g.addColorStop(0, `rgba(${color},0)`);
        g.addColorStop(1, `rgba(${color},0.9)`);
        ctx.strokeStyle = g;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(a.x + (b.x - a.x) * Math.max(0, p.t - 0.15), a.y + (b.y - a.y) * Math.max(0, p.t - 0.15));
        ctx.lineTo(x, y);
        ctx.stroke();
      }
      for (const layer of nodes)
        for (const n of layer) {
          ctx.fillStyle = "#0b0f18";
          ctx.strokeStyle = "rgba(139,123,255,0.45)";
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(n.x, n.y, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <canvas ref={ref} className="home-backdrop" />;
}

export function Home() {
  const list = experiments.list();
  return (
    <div className="home">
      <NeuralBackdrop />
      <div className="home-inner">
        <section className="hero">
          <h1>
            See neural networks <span className="grad-text">think</span>.
          </h1>
          <p>Build, train and dissect models live in your browser — every weight, gradient and activation in view.</p>
        </section>
        <section className="exp-grid">
          {list.map((e, i) => {
            const Icon = e.icon;
            const Preview = e.preview;
            return (
              <button key={e.id} className="exp-card" style={{ "--card-accent": e.accent, animationDelay: `${i * 60}ms` } as React.CSSProperties} onClick={() => navigate(e.id)}>
                <div className="exp-preview">{Preview && <Preview />}</div>
                <div className="exp-meta">
                  <div className="exp-title">
                    <Icon size={16} />
                    {e.label}
                    <ArrowRight size={15} className="exp-arrow" />
                  </div>
                  <p>{e.tagline}</p>
                  <div className="exp-tags">
                    {e.tags.map((t) => (
                      <span key={t}>{t}</span>
                    ))}
                  </div>
                </div>
              </button>
            );
          })}
        </section>
      </div>
    </div>
  );
}
