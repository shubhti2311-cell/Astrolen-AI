import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, Database, Sparkles, Activity, Radio, Brain, BarChart3 } from "lucide-react";
import { CosmicStar } from "../components/CosmicStar";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "AstroLens AI — AI-Powered Exoplanet Detection" },
      {
        name: "description",
        content:
          "Detect, classify, and analyze astronomical signals from noisy stellar light curves using intelligent AI pipelines built on TESS/Kepler data.",
      },
    ],
  }),
  component: Home,
});

const highlights = [
  { icon: Radio, title: "Signal Ingestion", text: "Fetch live TESS/Kepler curves or upload your own datasets." },
  { icon: Brain, title: "AI Classification", text: "Distinguish transits, eclipses, and false positives with confidence." },
  { icon: BarChart3, title: "Rich Visualization", text: "Periodograms, phase-folded curves, and transit detection plots." },
];

function Home() {
  return (
    <div className="mx-auto max-w-7xl px-4 sm:px-6">
      {/* Hero */}
      <section className="grid items-center gap-10 py-14 lg:grid-cols-2 lg:py-20">
        <div className="animate-[fade-in_0.6s_ease-out]">
          <span className="mb-4 inline-flex items-center gap-2 rounded-full border border-border bg-secondary/60 px-3 py-1 text-xs font-medium uppercase tracking-widest text-accent">
            <Sparkles className="h-3.5 w-3.5" /> ISRO Hackathon Project
          </span>
          <h1 className="text-4xl font-bold leading-tight text-foreground sm:text-5xl">
            AI Powered <span className="text-gradient">Exoplanet Detection</span> from Noisy Stellar
            Light Curves
          </h1>
          <p className="mt-5 max-w-xl text-lg text-muted-foreground">
            Detect, classify, and analyze astronomical signals using intelligent AI pipelines.
          </p>

          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              to="/analysis"
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-3 text-sm font-semibold text-primary-foreground transition-transform hover:scale-105 glow-orange"
            >
              Start Analysis <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/data-source"
              className="inline-flex items-center gap-2 rounded-lg border border-border bg-secondary px-5 py-3 text-sm font-semibold text-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
            >
              <Database className="h-4 w-4" /> Explore Dataset
            </Link>
            <Link
              to="/about"
              className="inline-flex items-center gap-2 rounded-lg px-5 py-3 text-sm font-semibold text-muted-foreground transition-colors hover:text-foreground"
            >
              Learn About Exoplanets
            </Link>
          </div>
        </div>

        {/* Realistic glowing star with revolving exoplanet */}
        <div className="relative animate-[scale-in_0.6s_ease-out]">
          <CosmicStar />
        </div>
      </section>


      {/* Highlights */}
      <section className="grid gap-5 pb-16 sm:grid-cols-3">
        {highlights.map((h) => (
          <div
            key={h.title}
            className="glass-card group rounded-2xl p-6 transition-transform hover:-translate-y-1"
          >
            <span className="mb-4 flex h-11 w-11 items-center justify-center rounded-xl bg-secondary text-accent transition-colors group-hover:bg-accent group-hover:text-accent-foreground">
              <h.icon className="h-5 w-5" />
            </span>
            <h3 className="text-lg font-semibold text-foreground">{h.title}</h3>
            <p className="mt-2 text-sm text-muted-foreground">{h.text}</p>
          </div>
        ))}
      </section>

      {/* Pipeline teaser */}
      <section className="glass-card mb-16 flex flex-col items-center gap-4 rounded-2xl p-8 text-center">
        <Activity className="h-8 w-8 text-accent animate-float-slow" />
        <h2 className="text-2xl font-bold text-foreground">A complete detection pipeline</h2>
        <p className="max-w-2xl text-muted-foreground">
          From raw photometry to explainable classification — AstroLens AI walks every signal
          through preprocessing, transit detection, parameter estimation, and confidence scoring.
        </p>
        <Link
          to="/analysis"
          className="mt-2 inline-flex items-center gap-2 rounded-lg bg-primary px-5 py-3 text-sm font-semibold text-primary-foreground transition-transform hover:scale-105"
        >
          View the pipeline <ArrowRight className="h-4 w-4" />
        </Link>
      </section>
    </div>
  );
}
