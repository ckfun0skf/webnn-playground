import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { sequential, type RGB } from "../../ui/canvas";
import { evalSurface, type SurfaceDescriptor, type SurfaceGrid } from "./functions";
import { arena, MAX_STEPS } from "./race";

const HEIGHT = 0.85;

function makeMapper(surface: SurfaceDescriptor, grid: SurfaceGrid) {
  const [x0, x1, y0, y1] = surface.domain;
  const half = Math.max(x1 - x0, y1 - y0) / 2;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  return (x: number, y: number, lift = 0): [number, number, number] => [
    (x - cx) / half,
    grid.norm(evalSurface(surface, x, y)) * HEIGHT + lift,
    -(y - cy) / half,
  ];
}

function Terrain({ surface, grid }: { surface: SurfaceDescriptor; grid: SurfaceGrid }) {
  const geometry = useMemo(() => {
    const { res } = grid;
    const [x0, x1, y0, y1] = surface.domain;
    const half = Math.max(x1 - x0, y1 - y0) / 2;
    const geo = new THREE.BufferGeometry();
    const pos = new Float32Array(res * res * 3);
    const col = new Float32Array(res * res * 3);
    const rgb: RGB = [0, 0, 0];
    for (let r = 0; r < res; r += 1)
      for (let c = 0; c < res; c += 1) {
        const i = r * res + c;
        const t = grid.norm(grid.values[i]);
        pos[i * 3] = ((c / (res - 1)) * (x1 - x0) - (x1 - x0) / 2) / half;
        pos[i * 3 + 1] = t * HEIGHT;
        pos[i * 3 + 2] = -(((1 - r / (res - 1)) * (y1 - y0) - (y1 - y0) / 2) / half);
        sequential(0.04 + t * 0.78, rgb);
        col[i * 3] = rgb[0] / 255;
        col[i * 3 + 1] = rgb[1] / 255;
        col[i * 3 + 2] = rgb[2] / 255;
      }
    const index: number[] = [];
    for (let r = 0; r < res - 1; r += 1)
      for (let c = 0; c < res - 1; c += 1) {
        const a = r * res + c;
        index.push(a, a + res, a + 1, a + 1, a + res, a + res + 1);
      }
    geo.setIndex(index);
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    geo.computeVertexNormals();
    return geo;
  }, [surface, grid]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <group>
      <mesh geometry={geometry}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.55} metalness={0.1} />
      </mesh>
      <mesh geometry={geometry} position={[0, 0.002, 0]}>
        <meshBasicMaterial wireframe color="#ffffff" transparent opacity={0.04} />
      </mesh>
    </group>
  );
}

function Trails({ surface, grid }: { surface: SurfaceDescriptor; grid: SurfaceGrid }) {
  const group = useRef<THREE.Group>(null);
  const map = useMemo(() => makeMapper(surface, grid), [surface, grid]);
  const objects = useRef<{ id: string; line: THREE.Line; head: THREE.Mesh; drawn: number }[]>([]);
  const lastRace = useRef<unknown>(null);

  useFrame(() => {
    const race = arena.race;
    const g = group.current;
    if (!race || !g) return;
    // Rebuild trail objects when the race changes.
    if (lastRace.current !== race) {
      lastRace.current = race;
      for (const o of objects.current) {
        g.remove(o.line, o.head);
        o.line.geometry.dispose();
      }
      objects.current = race.racers.map((r) => {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array((MAX_STEPS + 1) * 3), 3));
        geo.setDrawRange(0, 0);
        const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: r.color, linewidth: 2 }));
        const head = new THREE.Mesh(new THREE.SphereGeometry(0.028, 18, 18), new THREE.MeshBasicMaterial({ color: r.color }));
        const halo = new THREE.Mesh(new THREE.SphereGeometry(0.055, 18, 18), new THREE.MeshBasicMaterial({ color: r.color, transparent: true, opacity: 0.25, depthWrite: false }));
        head.add(halo);
        g.add(line, head);
        return { id: r.id, line, head, drawn: 0 };
      });
    }
    race.racers.forEach((r, i) => {
      const o = objects.current[i];
      const attr = o.line.geometry.getAttribute("position") as THREE.BufferAttribute;
      for (let k = o.drawn; k < r.length; k += 1) {
        const [X, Y, Z] = map(r.path[k * 2], r.path[k * 2 + 1], 0.012);
        attr.setXYZ(k, X, Y, Z);
      }
      if (r.length !== o.drawn) {
        attr.needsUpdate = true;
        o.drawn = r.length;
        o.line.geometry.setDrawRange(0, r.length);
      }
      const k = r.length - 1;
      const [X, Y, Z] = map(r.path[k * 2], r.path[k * 2 + 1], 0.03);
      o.head.position.set(X, Y, Z);
      o.head.visible = !r.diverged;
    });
  });

  const minima = surface.minima.map((m) => map(m[0], m[1], 0.01));
  const start = useRef<THREE.Mesh>(null);
  return (
    <group ref={group}>
      {minima.map((p, i) => (
        <mesh key={i} position={p} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.03, 0.045, 32]} />
          <meshBasicMaterial color="#ffffff" side={THREE.DoubleSide} transparent opacity={0.85} />
        </mesh>
      ))}
      <mesh ref={start} position={map(...(arena.race?.start ?? surface.start), 0.02)}>
        <octahedronGeometry args={[0.03]} />
        <meshBasicMaterial color="#ffffff" />
      </mesh>
    </group>
  );
}

const CAMERA: [number, number, number] = [2.3, 2.1, 2.7];
const BASE_DISTANCE = Math.hypot(...CAMERA);

/**
 * Frames the terrain for any aspect ratio: narrow (portrait) views pull the camera back
 * so the whole landscape fits, and the fog and zoom limits follow the distance.
 */
function Rig({ autoRotate }: { autoRotate: boolean }) {
  const { camera, size, scene } = useThree();
  const aspect = size.width / Math.max(1, size.height);
  const distance = BASE_DISTANCE * Math.max(1, 1.2 / aspect);
  useEffect(() => {
    camera.position.setLength(distance);
    const fog = scene.fog as THREE.Fog | null;
    if (fog) {
      fog.near = distance;
      fog.far = distance * 2;
    }
  }, [camera, scene, distance]);
  return <OrbitControls enableDamping autoRotate={autoRotate} autoRotateSpeed={0.6} minDistance={1.2} maxDistance={distance * 1.5} target={[0, 0, 0]} />;
}

export function Surface3D({ surface, grid, autoRotate }: { surface: SurfaceDescriptor; grid: SurfaceGrid; autoRotate: boolean }) {
  return (
    <Canvas camera={{ position: CAMERA, fov: 36 }} dpr={[1, 2]} gl={{ antialias: true }}>
      <color attach="background" args={["#080b12"]} />
      <fog attach="fog" args={["#080b12", 4, 8]} />
      <ambientLight intensity={0.55} />
      <directionalLight position={[2, 4, 1]} intensity={1.6} />
      <directionalLight position={[-3, 2, -2]} intensity={0.5} color="#8b7bff" />
      <group position={[0, -0.35, 0]}>
        <Terrain surface={surface} grid={grid} />
        <Trails surface={surface} grid={grid} />
      </group>
      <Rig autoRotate={autoRotate} />
    </Canvas>
  );
}
