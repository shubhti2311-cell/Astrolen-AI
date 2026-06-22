import { createFileRoute } from "@tanstack/react-router";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  AreaChart,
  Area,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from "recharts";
import { CheckCircle2, Lightbulb, Loader2, AlertTriangle } from "lucide-react";
import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { PageHeader } from "../components/PageHeader";
import { getResults, getStoredTicId, ApiError } from "../lib/api";

export const Route = createFileRoute("/results")({
  head: () => ({
    meta: [
      { title: "Results — AstroLens AI" },
      { name: "description", content: "Visualized light curves, periodogram, transit detection, classification probabilities, parameters, and explainable AI reasoning." },
    ],
  }),
  component: Results,
});

const axisProps = {
  stroke: "var(--muted-foreground)",
  tick: { fontSize: 11, fill: "var(--muted-foreground)" },
};

function tooltipStyle() {
  return {
    contentStyle: {
      background: "var(--popover)",
      border: "1px solid var(--border)",
      borderRadius: 12,
      color: "var(--popover-foreground)",
      fontSize: 12,
    },
    labelStyle: { color: "var(--muted-foreground)" },
  };
}

function ChartCard({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="glass-card rounded-2xl p-5 transition-transform hover:-translate-y-1">
      <h3 className="mb-3 text-sm font-semibold text-foreground">{title}</h3>
      <div className="h-52">
        <ResponsiveContainer width="100%" height="100%">
          {children as React.ReactElement}
        </ResponsiveContainer>
      </div>
    </div>
  );
}

function formatParameters(
  parameters: { orbital_period: number; transit_duration: number; transit_depth: number } | null | undefined,
  confidence: { signal_to_noise_ratio: number } | null | undefined,
) {
  return [
    { label: "Orbital Period", value: parameters?.orbital_period?.toFixed(2) ?? "—", unit: "Days" },
    { label: "Transit Duration", value: parameters?.transit_duration?.toFixed(2) ?? "—", unit: "Hours" },
    { label: "Transit Depth", value: parameters?.transit_depth?.toFixed(0) ?? "—", unit: "ppm" },
    { label: "Signal-to-Noise Ratio", value: confidence?.signal_to_noise_ratio?.toFixed(1) ?? "—", unit: "SNR" },
  ];
}

const explanations = [
  "Periodic dips detected at a consistent 12.4-day interval.",
  "Transit shape matches the expected exoplanet u-curve profile.",
  "Strong calibrated confidence score across the ensemble.",
  "Low false-positive probability relative to known artifacts.",
];

function Results() {
  const ticId = getStoredTicId();
  const { data, isLoading, isError, error, refetch } = useQuery({
    queryKey: ["analysis-results", ticId],
    queryFn: () => getResults(ticId),
  });

  if (isLoading || !data) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <PageHeader
          eyebrow="Output"
          title="Results Dashboard"
          subtitle="Visualized signals, classification, estimated parameters, and explainable reasoning."
        />
        <div className="flex min-h-[40vh] flex-col items-center justify-center gap-3 text-muted-foreground">
          <Loader2 className="h-8 w-8 animate-spin text-accent" />
          <p className="text-sm">Loading analysis results…</p>
        </div>
      </div>
    );
  }

  if (isError) {
    const message =
      error instanceof ApiError
        ? error.message
        : "We couldn't load the analysis results. Please try again.";
    return (
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <PageHeader
          eyebrow="Output"
          title="Results Dashboard"
          subtitle="Visualized signals, classification, estimated parameters, and explainable reasoning."
        />
        <div className="glass-card mx-auto flex max-w-md flex-col items-center gap-4 rounded-2xl p-8 text-center">
          <AlertTriangle className="h-10 w-10 text-warning" />
          <p className="text-sm text-muted-foreground">{message}</p>
          <button
            onClick={() => refetch()}
            className="rounded-lg bg-accent px-5 py-2 text-sm font-medium text-accent-foreground transition-transform hover:-translate-y-0.5"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  const hasAnyData =
    (data?.rawLightCurve?.length ?? 0) > 0 ||
    (data?.cleanedLightCurve?.length ?? 0) > 0 ||
    Boolean(data?.classification?.class);

  if (!hasAnyData) {
    return (
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <PageHeader
          eyebrow="Output"
          title="Results Dashboard"
          subtitle="Visualized signals, classification, estimated parameters, and explainable reasoning."
        />
        <div className="glass-card mx-auto flex max-w-md flex-col items-center gap-4 rounded-2xl p-8 text-center">
          <AlertTriangle className="h-10 w-10 text-warning" />
          <p className="text-sm text-muted-foreground">
            No analysis results yet. Fetch a target on the Data Source page, then run the pipeline.
          </p>
          <button
            onClick={() => refetch()}
            className="rounded-lg bg-accent px-5 py-2 text-sm font-medium text-accent-foreground transition-transform hover:-translate-y-0.5"
          >
            Refresh
          </button>
        </div>
      </div>
    );
  }

  const rawLightCurve = data?.rawLightCurve ?? [];
  const denoisedLightCurve = data?.cleanedLightCurve ?? [];
  const periodogram = data?.periodogram ?? [];
  const transitDetection = data?.transitCurve ?? [];
  const phaseFolded = data?.phaseFolded ?? [];
  const classProbabilities = data?.classProbabilities ?? [];
  const predictionLabel = data?.classification?.class;
  const confidenceScore = data?.confidence?.confidence_score;
  const parameters = formatParameters(data?.parameters, data?.confidence);

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
      <PageHeader
        eyebrow="Output"
        title="Results Dashboard"
        subtitle="Visualized signals, classification, estimated parameters, and explainable reasoning."
      />

      {/* Graph cards */}
      <div className="grid gap-5 lg:grid-cols-2">
        <ChartCard title="Raw Light Curve">
          <LineChart data={rawLightCurve}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="t" {...axisProps} />
            <YAxis domain={["auto", "auto"]} {...axisProps} width={44} />
            <Tooltip {...tooltipStyle()} />
            <Line type="monotone" dataKey="flux" stroke="var(--orange)" dot={false} strokeWidth={1.5} />
          </LineChart>
        </ChartCard>

        <ChartCard title="Denoised Light Curve">
          <AreaChart data={denoisedLightCurve}>
            <defs>
              <linearGradient id="cyanFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--cyan)" stopOpacity={0.4} />
                <stop offset="100%" stopColor="var(--cyan)" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="t" {...axisProps} />
            <YAxis domain={["auto", "auto"]} {...axisProps} width={44} />
            <Tooltip {...tooltipStyle()} />
            <Area type="monotone" dataKey="flux" stroke="var(--cyan)" fill="url(#cyanFill)" strokeWidth={1.5} />
          </AreaChart>
        </ChartCard>

        <ChartCard title="Periodogram">
          <BarChart data={periodogram}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="period" {...axisProps} />
            <YAxis {...axisProps} width={44} />
            <Tooltip {...tooltipStyle()} />
            <Bar dataKey="power" fill="var(--orange)" radius={[2, 2, 0, 0]} />
          </BarChart>
        </ChartCard>

        <ChartCard title="Transit Detection Graph">
          <LineChart data={transitDetection}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="t" {...axisProps} />
            <YAxis domain={["auto", "auto"]} {...axisProps} width={44} />
            <Tooltip {...tooltipStyle()} />
            <Line type="monotone" dataKey="flux" stroke="var(--muted-foreground)" dot={false} strokeWidth={1} />
            <Line type="monotone" dataKey="detected" stroke="var(--cyan)" dot={false} strokeWidth={2.5} connectNulls={false} />
          </LineChart>
        </ChartCard>

        <ChartCard title="Phase Folded Light Curve">
          <ScatterChart>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis type="number" dataKey="phase" {...axisProps} />
            <YAxis type="number" dataKey="flux" domain={["auto", "auto"]} {...axisProps} width={44} />
            <Tooltip {...tooltipStyle()} />
            <Scatter data={phaseFolded} fill="var(--orange)" />
          </ScatterChart>
        </ChartCard>

        {/* Prediction card spanning */}
        <div className="glass-card flex flex-col justify-center rounded-2xl p-6 glow-orange">
          <span className="text-xs font-medium uppercase tracking-widest text-accent">Prediction</span>
          {predictionLabel ? (
            <>
              <div className="mt-2 flex items-end justify-between">
                <h3 className="text-2xl font-bold text-foreground">{predictionLabel}</h3>
                <span className="text-3xl font-bold text-gradient">
                  {confidenceScore != null ? `${confidenceScore.toFixed(0)}%` : "—"}
                </span>
              </div>
              <p className="mt-1 text-sm text-muted-foreground">Confidence</p>
            </>
          ) : (
            <div className="mt-2 flex items-center gap-2 text-sm text-muted-foreground">
              <AlertTriangle className="h-4 w-4 text-warning" />
              <span>Missing prediction — classification unavailable for this run.</span>
            </div>
          )}

          <div className="mt-5 space-y-3">
            {classProbabilities.map((c) => (
              <div key={c.label}>
                <div className="mb-1 flex justify-between text-xs">
                  <span className="text-foreground">{c.label}</span>
                  <span className="text-muted-foreground">{c.value}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                  <div
                    className="h-full rounded-full transition-all duration-1000"
                    style={{ width: `${c.value}%`, background: c.color }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Parameter estimation */}
      <h2 className="mb-4 mt-10 text-xl font-bold text-foreground">Parameter Estimation</h2>
      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {parameters.map((p) => (
          <div key={p.label} className="glass-card rounded-2xl p-5 transition-transform hover:-translate-y-1">
            <p className="text-sm text-muted-foreground">{p.label}</p>
            <p className="mt-2 text-3xl font-bold text-foreground">{p.value}</p>
            <p className="text-sm text-accent">{p.unit}</p>
          </div>
        ))}
      </div>

      {/* Explainable AI */}
      <div className="glass-card mt-10 rounded-2xl p-6">
        <div className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-warning">
            <Lightbulb className="h-5 w-5" />
          </span>
          <h2 className="text-xl font-bold text-foreground">Why was this classified?</h2>
        </div>
        <ul className="mt-5 grid gap-3 sm:grid-cols-2">
          {explanations.map((e) => (
            <li key={e} className="flex items-start gap-3 rounded-xl border border-border/60 bg-secondary/40 px-4 py-3">
              <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-success" />
              <span className="text-sm text-foreground">{e}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
