import { useEffect, useMemo, useRef } from "react";
import { contours } from "d3-contour";
import { geoPath, geoTransform } from "d3-geo";
import { sequential, setupCanvas, useSize, type RGB } from "../../ui/canvas";
import { useTip } from "../../ui/controls";
import { evalSurface, type SurfaceDescriptor, type SurfaceGrid } from "./functions";
import { arena, useArena } from "./race";

/** Top-down heatmap with iso-lines, optimizer trails, and click-to-set start point. */
export function Contour({ surface, grid }: { surface: SurfaceDescriptor; grid: SurfaceGrid }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const setStart = useArena((s) => s.setStart);
  const [x0, x1, y0, y1] = surface.domain;

  // Fit the domain into the panel preserving aspect ratio.
  const view = useMemo(() => {
    const aspect = (x1 - x0) / (y1 - y0);
    let w = size.width;
    let h = w / aspect;
    if (h > size.height) {
      h = size.height;
      w = h * aspect;
    }
    return { w, h, ox: (size.width - w) / 2, oy: (size.height - h) / 2 };
  }, [size, x0, x1, y0, y1]);

  // Static background (heatmap + contours) rendered once per surface/size.
  const background = useMemo(() => {
    if (!view.w) return null;
    const off = document.createElement("canvas");
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    off.width = Math.round(view.w * dpr);
    off.height = Math.round(view.h * dpr);
    const ctx = off.getContext("2d")!;
    const { res } = grid;
    const small = document.createElement("canvas");
    small.width = res;
    small.height = res;
    const sctx = small.getContext("2d")!;
    const img = sctx.createImageData(res, res);
    const rgb: RGB = [0, 0, 0];
    const norm = new Float64Array(res * res);
    for (let i = 0; i < res * res; i += 1) {
      const t = grid.norm(grid.values[i]);
      norm[i] = t;
      sequential(0.04 + t * 0.7, rgb);
      img.data[i * 4] = rgb[0] * 0.62;
      img.data[i * 4 + 1] = rgb[1] * 0.62;
      img.data[i * 4 + 2] = rgb[2] * 0.62;
      img.data[i * 4 + 3] = 255;
    }
    sctx.putImageData(img, 0, 0);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(small, 0, 0, off.width, off.height);
    const sx = off.width / (res - 1);
    const sy = off.height / (res - 1);
    const path = geoPath(
      geoTransform({
        point(x, y) {
          this.stream.point(x * sx - sx / 2, y * sy - sy / 2);
        },
      }),
      ctx,
    );
    const levels = Array.from({ length: 22 }, (_, i) => (i + 1) / 23);
    ctx.lineWidth = 1 * dpr;
    for (const c of contours().size([res, res]).thresholds(levels)(Array.from(norm))) {
      ctx.strokeStyle = `rgba(236,242,255,${0.06 + 0.16 * (1 - c.value)})`;
      ctx.beginPath();
      path(c);
      ctx.stroke();
    }
    return off;
  }, [grid, view.w, view.h]);

  const toPx = (x: number, y: number) => [view.ox + ((x - x0) / (x1 - x0)) * view.w, view.oy + ((y1 - y) / (y1 - y0)) * view.h] as const;

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const c = canvas.current;
      if (c && size.width && background) {
        const ctx = setupCanvas(c, size.width, size.height);
        ctx.drawImage(background, view.ox, view.oy, view.w, view.h);
        const race = arena.race;
        for (const [mx, my] of surface.minima) {
          const [X, Y] = toPx(mx, my);
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(X, Y, 6, 0, Math.PI * 2);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(X - 9, Y);
          ctx.lineTo(X + 9, Y);
          ctx.moveTo(X, Y - 9);
          ctx.lineTo(X, Y + 9);
          ctx.stroke();
        }
        if (race) {
          const [sX, sY] = toPx(race.start[0], race.start[1]);
          ctx.fillStyle = "#fff";
          ctx.beginPath();
          ctx.moveTo(sX, sY - 6);
          ctx.lineTo(sX + 6, sY);
          ctx.lineTo(sX, sY + 6);
          ctx.lineTo(sX - 6, sY);
          ctx.fill();
          for (const r of race.racers) {
            ctx.strokeStyle = r.color;
            ctx.lineWidth = 2;
            ctx.lineJoin = "round";
            ctx.globalAlpha = r.diverged ? 0.4 : 1;
            ctx.beginPath();
            for (let k = 0; k < r.length; k += 1) {
              const [X, Y] = toPx(r.path[k * 2], r.path[k * 2 + 1]);
              if (k) ctx.lineTo(X, Y);
              else ctx.moveTo(X, Y);
            }
            ctx.stroke();
            if (!r.diverged) {
              const [X, Y] = toPx(r.path[(r.length - 1) * 2], r.path[(r.length - 1) * 2 + 1]);
              ctx.shadowColor = r.color;
              ctx.shadowBlur = 14;
              ctx.fillStyle = r.color;
              ctx.beginPath();
              ctx.arc(X, Y, 5, 0, Math.PI * 2);
              ctx.fill();
              ctx.shadowBlur = 0;
              ctx.strokeStyle = "#06080d";
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
            ctx.globalAlpha = 1;
          }
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  });

  const toData = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    return [x0 + ((px - view.ox) / view.w) * (x1 - x0), y1 - ((py - view.oy) / view.h) * (y1 - y0)] as [number, number];
  };

  return (
    <div ref={wrap} className="contour">
      <canvas
        ref={canvas}
        className="chart-canvas"
        style={{ cursor: "crosshair" }}
        onPointerMove={(e) => {
          const [x, y] = toData(e);
          if (x < x0 || x > x1 || y < y0 || y > y1) return useTip.getState().hide();
          useTip.getState().show(e.clientX, e.clientY, (
            <div className="mono" style={{ display: "grid", gap: 2 }}>
              <span>
                ({x.toFixed(2)}, {y.toFixed(2)})
              </span>
              <span className="muted">f = {evalSurface(surface, x, y).toPrecision(4)}</span>
              <span className="muted" style={{ fontFamily: "var(--font)" }}>Click to start here</span>
            </div>
          ));
        }}
        onPointerLeave={() => useTip.getState().hide()}
        onClick={(e) => {
          const [x, y] = toData(e);
          if (x >= x0 && x <= x1 && y >= y0 && y <= y1) setStart([x, y]);
        }}
      />
    </div>
  );
}
