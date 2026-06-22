import { useEffect, useRef, useState } from "react";
import { createFileRoute, Link } from "@tanstack/react-router";
import {
  Database,
  Filter,
  ScanLine,
  Brain,
  Ruler,
  Gauge,
  LineChart,
  Play,
  RotateCcw,
  ArrowDown,
  Check,
  Loader2,
  Clock,
} from "lucide-react";
import { PageHeader } from "../components/PageHeader";

export const Route = createFileRoute("/analysis")({
  head: () => ({
    meta: [
      { title: "Analysis Pipeline — AstroLens AI" },
      { name: "description", content: "Watch the AI detection pipeline run through preprocessing, transit detection, classification, and confidence scoring." },
    ],
  }),
  component: Analysis,
});

const stages = [
  { name: "Raw Data", icon: Database, desc: "Ingest the photometric time series from the selected source." },
  { name: "Preprocessing", icon: Filter, desc: "Detrend, normalize, and remove instrumental systematics & noise." },
  { name: "Transit Detection", icon: ScanLine, desc: "Search for periodic dips using box least squares (BLS)." },
  { name: "Classification", icon: Brain, desc: "Neural network classifies the signal type and likelihood." },
  { name: "Parameter Estimation", icon: Ruler, desc: "Estimate period, duration, depth, and transit geometry." },
  { name: "Confidence Scoring", icon: Gauge, desc: "Compute calibrated confidence and false-positive metrics." },
  { name: "Visualization", icon: LineChart, desc: "Render light curves, periodograms, and phase-folded plots." },
];

type Status = "Waiting" | "Processing" | "Completed";

function Analysis() {
  const [active, setActive] = useState(-1); // -1 = not started
  const [running, setRunning] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const statusOf = (i: number): Status => {
    if (active === -1) return "Waiting";
    if (i < active) return "Completed";
    if (i === active) return running ? "Processing" : "Completed";
    return "Waiting";
  };

  const done = active >= stages.length - 1 && !running;
  const progress =
    active === -1 ? 0 : Math.round(((active + (running ? 0.5 : 1)) / stages.length) * 100);

  useEffect(() => {
    if (!running) return;
    timer.current = setTimeout(() => {
      setActive((prev) => {
        if (prev >= stages.length - 1) {
          setRunning(false);
          return prev;
        }
        return prev + 1;
      });
    }, 1100);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [active, running]);

  const start = () => {
    setActive(0);
    setRunning(true);
  };
  const reset = () => {
    setRunning(false);
    setActive(-1);
  };

  return (
    <div className="mx-auto max-w-3xl px-4 py-12 sm:px-6">
      <PageHeader
        eyebrow="Pipeline"
        title="AI Analysis Pipeline"
        subtitle="Each signal flows through seven connected stages from raw photometry to explainable visualization."
      />

      {/* Controls + progress */}
      <div className="glass-card mb-8 rounded-2xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex gap-3">
            <button
              onClick={start}
              disabled={running}
              className="inline-flex items-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground transition-transform hover:scale-[1.03] disabled:opacity-60"
            >
              {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {running ? "Running..." : "Run Pipeline"}
            </button>
            <button
              onClick={reset}
              className="inline-flex items-center gap-2 rounded-lg border border-border bg-secondary px-4 py-2.5 text-sm font-semibold text-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
            >
              <RotateCcw className="h-4 w-4" /> Reset
            </button>
          </div>
          <span className="text-sm font-medium text-muted-foreground">{progress}% complete</span>
        </div>
        <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-secondary">
          <div
            className="h-full rounded-full bg-gradient-to-r from-orange to-cyan transition-all duration-700"
            style={{ width: `${progress}%` }}
          />
        </div>
      </div>

      {/* Stage flow */}
      <div className="flex flex-col items-stretch">
        {stages.map((s, i) => {
          const status = statusOf(i);
          return (
            <div key={s.name}>
              <div
                className={`glass-card flex items-center gap-4 rounded-2xl p-5 transition-all duration-500 ${
                  status === "Processing"
                    ? "glow-cyan scale-[1.02] border-cyan/40"
                    : status === "Completed"
                      ? "border-success/30"
                      : "opacity-70"
                }`}
              >
                <span
                  className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-xl ${
                    status === "Completed"
                      ? "bg-success/20 text-success"
                      : status === "Processing"
                        ? "bg-cyan/20 text-cyan"
                        : "bg-secondary text-muted-foreground"
                  }`}
                >
                  <s.icon className="h-6 w-6" />
                </span>
                <div className="min-w-0 flex-1">
                  <h3 className="font-semibold text-foreground">{s.name}</h3>
                  <p className="text-sm text-muted-foreground">{s.desc}</p>
                </div>
                <StatusBadge status={status} />
              </div>

              {i < stages.length - 1 && (
                <div className="flex justify-center py-1.5">
                  <ArrowDown
                    className={`h-5 w-5 transition-colors ${
                      i < active ? "text-success" : "text-border"
                    }`}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {done && (
        <div className="glass-card mt-8 flex flex-col items-center gap-3 rounded-2xl p-6 text-center animate-[scale-in_0.4s_ease-out]">
          <Check className="h-8 w-8 text-success" />
          <h3 className="text-lg font-semibold text-foreground">Pipeline complete</h3>
          <p className="text-sm text-muted-foreground">All stages finished successfully.</p>
          <Link
            to="/results"
            className="mt-2 rounded-lg bg-primary px-5 py-3 text-sm font-semibold text-primary-foreground transition-transform hover:scale-105"
          >
            View Results
          </Link>
        </div>
      )}
    </div>
  );
}

function StatusBadge({ status }: { status: Status }) {
  const map = {
    Waiting: { cls: "bg-secondary text-muted-foreground", icon: Clock },
    Processing: { cls: "bg-cyan/20 text-cyan", icon: Loader2 },
    Completed: { cls: "bg-success/20 text-success", icon: Check },
  } as const;
  const { cls, icon: Icon } = map[status];
  return (
    <span className={`inline-flex shrink-0 items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium ${cls}`}>
      <Icon className={`h-3.5 w-3.5 ${status === "Processing" ? "animate-spin" : ""}`} />
      {status}
    </span>
  );
}
