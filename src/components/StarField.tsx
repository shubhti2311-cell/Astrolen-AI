import { useEffect, useMemo, useRef, useState } from "react";

interface Star {
  top: string;
  left: string;
  size: number;
  delay: string;
  duration: string;
}

interface Particle {
  left: string;
  size: number;
  delay: string;
  duration: string;
  hue: "cyan" | "orange" | "white";
}

function makeStars(count: number): Star[] {
  return Array.from({ length: count }, () => ({
    top: `${Math.random() * 100}%`,
    left: `${Math.random() * 100}%`,
    size: Math.random() * 2 + 0.5,
    delay: `${Math.random() * 4}s`,
    duration: `${Math.random() * 3 + 2}s`,
  }));
}

function makeParticles(count: number): Particle[] {
  const hues: Particle["hue"][] = ["cyan", "orange", "white", "white"];
  return Array.from({ length: count }, () => ({
    left: `${Math.random() * 100}%`,
    size: Math.random() * 2.5 + 1,
    delay: `${Math.random() * 18}s`,
    duration: `${Math.random() * 16 + 14}s`,
    hue: hues[Math.floor(Math.random() * hues.length)],
  }));
}

const hueColor: Record<Particle["hue"], string> = {
  cyan: "oklch(0.78 0.14 200)",
  orange: "oklch(0.74 0.17 45)",
  white: "oklch(0.95 0.01 250)",
};

/**
 * Immersive deep-space backdrop: layered nebula glow, three parallax star
 * layers that respond to scroll + pointer, and slow drifting particles.
 * Fixed and pointer-events-none so it sits behind all content.
 */
export function StarField() {
  const far = useMemo(() => makeStars(80), []);
  const mid = useMemo(() => makeStars(50), []);
  const near = useMemo(() => makeStars(28), []);
  const particles = useMemo(() => makeParticles(26), []);

  // Random positions differ between server and client, so only render the
  // star layers after mount to avoid SSR hydration mismatches.
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const rootRef = useRef<HTMLDivElement>(null);


  useEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    let raf = 0;
    let scrollY = window.scrollY;
    let mx = 0;
    let my = 0;

    const apply = () => {
      raf = 0;
      el.style.setProperty("--sy", String(scrollY));
      el.style.setProperty("--mx", String(mx));
      el.style.setProperty("--my", String(my));
    };
    const schedule = () => {
      if (!raf) raf = requestAnimationFrame(apply);
    };

    const onScroll = () => {
      scrollY = window.scrollY;
      schedule();
    };
    const onMove = (e: PointerEvent) => {
      mx = (e.clientX / window.innerWidth - 0.5) * 2;
      my = (e.clientY / window.innerHeight - 0.5) * 2;
      schedule();
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("pointermove", onMove);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div
      ref={rootRef}
      aria-hidden
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden"
      style={
        {
          "--sy": 0,
          "--mx": 0,
          "--my": 0,
          background:
            "radial-gradient(circle at 18% 18%, oklch(0.34 0.12 280 / 0.4), transparent 46%), radial-gradient(circle at 82% 58%, oklch(0.34 0.11 210 / 0.34), transparent 46%), radial-gradient(circle at 50% 92%, oklch(0.3 0.1 30 / 0.2), transparent 52%)",
        } as React.CSSProperties
      }
    >
      {mounted && (
        <>
      {/* Far layer — slowest parallax */}

      <div
        className="absolute inset-0"
        style={{
          transform:
            "translate3d(calc(var(--mx) * 6px), calc(var(--sy) * 0.02px + var(--my) * 6px), 0)",
        }}
      >
        {far.map((s, i) => (
          <span
            key={`f${i}`}
            className="absolute rounded-full bg-foreground/70"
            style={{
              top: s.top,
              left: s.left,
              width: `${s.size}px`,
              height: `${s.size}px`,
              animation: `twinkle ${s.duration} ease-in-out ${s.delay} infinite`,
            }}
          />
        ))}
      </div>

      {/* Mid layer */}
      <div
        className="absolute inset-0"
        style={{
          transform:
            "translate3d(calc(var(--mx) * 16px), calc(var(--sy) * 0.06px + var(--my) * 16px), 0)",
        }}
      >
        {mid.map((s, i) => (
          <span
            key={`m${i}`}
            className="absolute rounded-full bg-foreground"
            style={{
              top: s.top,
              left: s.left,
              width: `${s.size + 0.4}px`,
              height: `${s.size + 0.4}px`,
              animation: `twinkle ${s.duration} ease-in-out ${s.delay} infinite`,
            }}
          />
        ))}
      </div>

      {/* Near layer — fastest parallax, brightest */}
      <div
        className="absolute inset-0"
        style={{
          transform:
            "translate3d(calc(var(--mx) * 34px), calc(var(--sy) * 0.12px + var(--my) * 34px), 0)",
        }}
      >
        {near.map((s, i) => (
          <span
            key={`n${i}`}
            className="absolute rounded-full bg-foreground"
            style={{
              top: s.top,
              left: s.left,
              width: `${s.size + 1}px`,
              height: `${s.size + 1}px`,
              boxShadow: "0 0 6px oklch(0.95 0.01 250 / 0.8)",
              animation: `twinkle ${s.duration} ease-in-out ${s.delay} infinite`,
            }}
          />
        ))}
      </div>

      {/* Drifting particles */}
      <div className="absolute inset-0">
        {particles.map((p, i) => (
          <span
            key={`p${i}`}
            className="absolute bottom-[-10%] rounded-full"
            style={{
              left: p.left,
              width: `${p.size}px`,
              height: `${p.size}px`,
              background: hueColor[p.hue],
              boxShadow: `0 0 8px ${hueColor[p.hue]}`,
              opacity: 0.7,
              animation: `drift ${p.duration} linear ${p.delay} infinite`,
            }}
          />
        ))}
      </div>
        </>
      )}
    </div>

  );
}
