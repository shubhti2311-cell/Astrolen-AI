import { useEffect, useRef } from "react";

/**
 * A realistic, glowing 3D-style star rendered entirely in CSS, with a small
 * exoplanet revolving along a glowing orbital path. The whole orbital plane
 * gently rotates in response to scroll (scroll-based orbit animation), while
 * the planet revolves continuously.
 */
export function CosmicStar() {
  const planeRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = planeRef.current;
    if (!el) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    let raf = 0;
    const apply = () => {
      raf = 0;
      const rot = window.scrollY * 0.08;
      el.style.setProperty("--scroll-rot", `${rot}deg`);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(apply);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    apply();
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div className="relative mx-auto aspect-square w-full max-w-[460px] select-none">
      {/* Outer corona glow */}
      <div
        className="absolute left-1/2 top-1/2 h-[78%] w-[78%] -translate-x-1/2 -translate-y-1/2 rounded-full blur-2xl"
        style={{
          background:
            "radial-gradient(circle, oklch(0.78 0.18 55 / 0.85), oklch(0.6 0.2 35 / 0.45) 45%, transparent 72%)",
          animation: "corona-pulse 6s ease-in-out infinite",
        }}
      />

      {/* Lens flare streak */}
      <div
        className="absolute left-1/2 top-1/2 h-[2px] w-[140%]"
        style={{
          background:
            "linear-gradient(90deg, transparent, oklch(0.85 0.16 60 / 0.7) 35%, oklch(0.95 0.05 60 / 0.9) 50%, oklch(0.85 0.16 60 / 0.7) 65%, transparent)",
          transform: "translate(-50%, -50%)",
          animation: "flare-flicker 5s ease-in-out infinite",
        }}
      />

      {/* Orbital plane — rotates with scroll */}
      <div
        ref={planeRef}
        className="absolute inset-0"
        style={{
          transform: "rotate(var(--scroll-rot, 0deg))",
          transition: "transform 0.2s linear",
        }}
      >
        {/* Glowing orbital paths */}
        {[
          { size: "92%", color: "oklch(0.78 0.14 200 / 0.35)" },
          { size: "74%", color: "oklch(0.78 0.14 200 / 0.22)" },
          { size: "108%", color: "oklch(0.74 0.17 45 / 0.22)" },
        ].map((o) => (
          <div
            key={o.size}
            className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full"
            style={{
              width: o.size,
              height: o.size,
              border: `1px solid ${o.color}`,
              boxShadow: `0 0 18px -2px ${o.color}, inset 0 0 18px -6px ${o.color}`,
            }}
          />
        ))}

        {/* Revolving exoplanet on the inner orbit */}
        <div className="absolute left-1/2 top-1/2 h-0 w-0">
          <div
            style={{
              ["--orbit-r" as string]: "37%",
              animation: "revolve 14s linear infinite",
            }}
          >
            <span
              className="block h-4 w-4 rounded-full"
              style={{
                background:
                  "radial-gradient(circle at 32% 30%, oklch(0.9 0.06 210), oklch(0.55 0.12 230) 60%, oklch(0.32 0.08 250))",
                boxShadow:
                  "0 0 14px oklch(0.78 0.14 200 / 0.9), inset -2px -2px 4px oklch(0.2 0.05 250 / 0.8)",
              }}
            />
          </div>
        </div>

        {/* A second, smaller distant planet on the outer orbit */}
        <div className="absolute left-1/2 top-1/2 h-0 w-0">
          <div
            style={{
              ["--orbit-r" as string]: "54%",
              animation: "revolve 26s linear infinite reverse",
            }}
          >
            <span
              className="block h-2.5 w-2.5 rounded-full"
              style={{
                background:
                  "radial-gradient(circle at 32% 30%, oklch(0.88 0.1 60), oklch(0.55 0.14 40) 65%, oklch(0.3 0.07 40))",
                boxShadow: "0 0 10px oklch(0.74 0.17 45 / 0.9)",
              }}
            />
          </div>
        </div>
      </div>

      {/* The star body */}
      <div className="absolute left-1/2 top-1/2 h-[46%] w-[46%] -translate-x-1/2 -translate-y-1/2">
        {/* base sphere */}
        <div
          className="absolute inset-0 rounded-full"
          style={{
            background:
              "radial-gradient(circle at 38% 34%, oklch(0.99 0.04 90), oklch(0.86 0.16 70) 32%, oklch(0.72 0.2 45) 62%, oklch(0.52 0.19 35) 100%)",
            boxShadow:
              "0 0 60px 8px oklch(0.74 0.18 50 / 0.7), 0 0 120px 24px oklch(0.62 0.2 40 / 0.4)",
          }}
        />
        {/* rotating surface texture for 3D plasma feel */}
        <div
          className="absolute inset-0 overflow-hidden rounded-full"
          style={{ mixBlendMode: "soft-light", opacity: 0.6 }}
        >
          <div
            className="absolute inset-[-15%]"
            style={{
              background:
                "radial-gradient(circle at 30% 40%, oklch(0.95 0.06 80 / 0.5), transparent 22%), radial-gradient(circle at 68% 30%, oklch(0.45 0.16 35 / 0.5), transparent 18%), radial-gradient(circle at 60% 70%, oklch(0.5 0.16 30 / 0.45), transparent 26%), radial-gradient(circle at 38% 72%, oklch(0.95 0.05 70 / 0.4), transparent 20%)",
              animation: "spin-slow 50s linear infinite",
            }}
          />
        </div>
        {/* spherical shading rim */}
        <div
          className="absolute inset-0 rounded-full"
          style={{
            background:
              "radial-gradient(circle at 65% 72%, transparent 52%, oklch(0.3 0.12 30 / 0.55) 100%)",
          }}
        />

      </div>
    </div>
  );
}
