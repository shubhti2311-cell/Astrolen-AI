import { createFileRoute, Link } from "@tanstack/react-router";
import { Database, Target, Gauge, Globe2, ArrowUpRight } from "lucide-react";
import { PageHeader } from "../components/PageHeader";
import { recentActivity } from "../lib/mock-data";

export const Route = createFileRoute("/dashboard")({
  head: () => ({
    meta: [
      { title: "Dashboard — AstroLens AI" },
      { name: "description", content: "Overview of datasets analyzed, transit candidates, confidence scores, and detected exoplanets." },
    ],
  }),
  component: Dashboard,
});

const stats = [
  { icon: Database, label: "Datasets Analyzed", value: "1,284", delta: "+38 today", color: "cyan" },
  { icon: Target, label: "Transit Candidates", value: "342", delta: "+12 today", color: "orange" },
  { icon: Gauge, label: "Avg. Confidence Score", value: "94.2%", delta: "+1.4%", color: "success" },
  { icon: Globe2, label: "Detected Exoplanets", value: "87", delta: "+3 this week", color: "orange" },
];

const toneClass: Record<string, string> = {
  cyan: "text-cyan",
  orange: "text-orange",
  success: "text-success",
};

const dotClass: Record<string, string> = {
  cyan: "bg-cyan",
  orange: "bg-orange",
  success: "bg-success",
};

function Dashboard() {
  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
      <PageHeader
        eyebrow="Overview"
        title="Mission Dashboard"
        subtitle="A live snapshot of AstroLens AI detection activity across telescope datasets."
      />

      {/* Stat cards */}
      <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {stats.map((s) => (
          <Link
            key={s.label}
            to="/results"
            className="glass-card group rounded-2xl p-6 transition-transform hover:-translate-y-1"
          >
            <div className="flex items-start justify-between">
              <span className={`flex h-11 w-11 items-center justify-center rounded-xl bg-secondary ${toneClass[s.color]}`}>
                <s.icon className="h-5 w-5" />
              </span>
              <ArrowUpRight className="h-4 w-4 text-muted-foreground transition-colors group-hover:text-foreground" />
            </div>
            <p className="mt-5 text-3xl font-bold text-foreground">{s.value}</p>
            <p className="mt-1 text-sm text-muted-foreground">{s.label}</p>
            <p className={`mt-2 text-xs font-medium ${toneClass[s.color]}`}>{s.delta}</p>
          </Link>
        ))}
      </div>

      {/* Recent activity + quick actions */}
      <div className="mt-8 grid gap-6 lg:grid-cols-3">
        <div className="glass-card rounded-2xl p-6 lg:col-span-2">
          <h2 className="text-lg font-semibold text-foreground">Recent Activity</h2>
          <ul className="mt-4 space-y-2">
            {recentActivity.map((a, i) => (
              <li
                key={i}
                className="flex items-center justify-between rounded-xl border border-border/60 bg-secondary/40 px-4 py-3"
              >
                <span className="flex items-center gap-3">
                  <span className={`h-2.5 w-2.5 rounded-full ${dotClass[a.tone]} animate-pulse-ring`} />
                  <span className="text-sm text-foreground">{a.text}</span>
                </span>
                <span className="text-xs text-muted-foreground">{a.time}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="glass-card flex flex-col gap-3 rounded-2xl p-6">
          <h2 className="text-lg font-semibold text-foreground">Quick Actions</h2>
          <Link
            to="/data-source"
            className="rounded-xl bg-primary px-4 py-3 text-center text-sm font-semibold text-primary-foreground transition-transform hover:scale-[1.02]"
          >
            Add Data Source
          </Link>
          <Link
            to="/analysis"
            className="rounded-xl border border-border bg-secondary px-4 py-3 text-center text-sm font-semibold text-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          >
            Run Pipeline
          </Link>
          <Link
            to="/results"
            className="rounded-xl border border-border bg-secondary px-4 py-3 text-center text-sm font-semibold text-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          >
            View Results
          </Link>
        </div>
      </div>
    </div>
  );
}
