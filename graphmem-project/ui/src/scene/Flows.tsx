import { useMemo, useRef, useState } from "react";
import { useFrame } from "@react-three/fiber";
import { Html } from "@react-three/drei";
import { Color, Group, Mesh, MeshBasicMaterial } from "three";
import { ZONES } from "../layout";
import { useStore, type Packet } from "../store";
import { lane, laneWaypoints } from "./curves";

// Glowing ground lanes that run from every zone to the memory core, with a slow ambient pulse on each.
export function Lanes() {
  const lanes = useMemo(() => ZONES.map((z) => {
    const pts = laneWaypoints(z.id);
    const segs = [];
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1];
      const len = a.distanceTo(b);
      segs.push({ pos: [(a.x + b.x) / 2, 0.1, (a.z + b.z) / 2] as [number, number, number],
        size: (Math.abs(a.x - b.x) > Math.abs(a.z - b.z) ? [len, 0.04, 0.3] : [0.3, 0.04, len]) as [number, number, number] });
    }
    return { id: z.id, color: new Color(z.color).multiplyScalar(1.1), segs };
  }), []);
  const dots = useRef<Group>(null);
  const curves = useMemo(() => ZONES.map((z) => lane(z.id, "hub")), []);
  useFrame(({ clock }) => {
    dots.current?.children.forEach((d, i) => {
      const k = (clock.elapsedTime * 0.07 + i * 0.173) % 1;
      d.position.copy(curves[i].getPoint(k));
      (d as Mesh).scale.setScalar(0.7 + Math.sin(k * Math.PI) * 0.5);
    });
  });
  return (
    <group>
      {lanes.map((l) => l.segs.map((s, i) => (
        <mesh key={l.id + i} position={s.pos}>
          <boxGeometry args={s.size} />
          <meshBasicMaterial toneMapped={false} color={l.color} transparent opacity={0.4} />
        </mesh>
      )))}
      <group ref={dots}>
        {ZONES.map((z) => (
          <mesh key={z.id}>
            <sphereGeometry args={[0.2, 10, 10]} />
            <meshBasicMaterial toneMapped={false} color={new Color(z.color).multiplyScalar(3)} />
          </mesh>
        ))}
      </group>
    </group>
  );
}

// One moving packet. While it travels it carries a small chip saying what it is.
function PacketMesh({ p, focused }: { p: Packet; focused: boolean }) {
  const g = useRef<Group>(null);
  const ball = useRef<Mesh>(null);
  const [live, setLive] = useState(false);
  const c = useMemo(() => lane(p.from, p.to), [p.from, p.to]);
  const color = useMemo(() => new Color(p.color).multiplyScalar(4), [p.color]);
  const set = useStore((s) => s.set);
  useFrame(() => {
    const grp = g.current, m = ball.current;
    if (!grp || !m) return;
    const k = (performance.now() - p.born) / p.duration;
    const on = k >= 0 && k <= 1;
    grp.visible = on;
    if (on !== live) setLive(on);
    if (!on) return;
    const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    c.getPoint(e, grp.position);
    grp.position.y = 0.55 + Math.sin(k * Math.PI) * 0.5;
    (m.material as MeshBasicMaterial).opacity = Math.min(1, (1 - k) * 4);
  });
  return (
    <group ref={g} visible={false}>
      <mesh ref={ball}>
        <sphereGeometry args={[0.42, 16, 16]} />
        <meshBasicMaterial toneMapped={false} color={color} transparent />
      </mesh>
      {p.label && live && (
        <Html position={[0, 1.6, 0]} center distanceFactor={40} zIndexRange={[40, 0]}>
          <button className={`pkt-chip ${focused ? "focus" : ""}`} style={{ ["--c" as string]: p.color }}
            onMouseEnter={() => p.msg && set({ focusMsg: p.msg })} onMouseLeave={() => set({ focusMsg: undefined })}>
            {p.label}
          </button>
        </Html>
      )}
    </group>
  );
}

// Fact written (zone -> core), facts delivered (core -> agent), push to an inbox, hand-offs and routing.
export function Packets() {
  const packets = useStore((s) => s.packets);
  const focus = useStore((s) => s.focusMsg);
  return <group>{packets.map((p) => <PacketMesh key={p.id} p={p} focused={!!focus && p.msg === focus} />)}</group>;
}

// When a message is hovered in the log, light up the lanes it travelled along.
export function RouteHighlight() {
  const focus = useStore((s) => s.focusMsg);
  const msg = useStore((s) => (s.focusMsg ? s.messages.find((m) => m.id === s.focusMsg) : undefined));
  const ref = useRef<Group>(null);
  const segs = useMemo(() => {
    if (!msg) return [];
    const ends = [msg.from, msg.to].filter((e) => e !== "hub" && e !== "user");
    const out: { pos: [number, number, number]; size: [number, number, number] }[] = [];
    for (const id of ends) {
      const pts = laneWaypoints(id);
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1];
        const len = a.distanceTo(b);
        out.push({ pos: [(a.x + b.x) / 2, 0.16, (a.z + b.z) / 2],
          size: Math.abs(a.x - b.x) > Math.abs(a.z - b.z) ? [len, 0.08, 0.6] : [0.6, 0.08, len] });
      }
    }
    return out;
  }, [msg]);
  const col = useMemo(() => new Color(msg?.color ?? "#ffffff"), [msg?.color]);
  useFrame(({ clock }) => {
    ref.current?.children.forEach((c) => {
      ((c as Mesh).material as MeshBasicMaterial).color.copy(col).multiplyScalar(2.2 + Math.sin(clock.elapsedTime * 6) * 1.2);
    });
  });
  if (!focus || !msg) return null;
  return (
    <group ref={ref}>
      {segs.map((s, i) => (
        <mesh key={i} position={s.pos}>
          <boxGeometry args={s.size} />
          <meshBasicMaterial toneMapped={false} color={col} />
        </mesh>
      ))}
    </group>
  );
}
