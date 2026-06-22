import { createFileRoute } from "@tanstack/react-router";
import { Target, Workflow, Boxes, Users, Github, Linkedin } from "lucide-react";
import { PageHeader } from "../components/PageHeader";

export const Route = createFileRoute("/about")({
  head: () => ({
    meta: [
      { title: "About Project — AstroLens AI" },
      { name: "description", content: "Problem statement, methodology, technologies, and the team behind AstroLens AI." },
    ],
  }),
  component: About,
});

const methodology = [
  { step: "01", title: "Data Acquisition", text: "Pull TESS/Kepler light curves via Lightkurve or accept uploaded photometry." },
  { step: "02", title: "Preprocessing", text: "Detrend and denoise signals using wavelet transforms (PyWavelets)." },
  { step: "03", title: "Detection", text: "Run box-least-squares search to surface periodic transit candidates." },
  { step: "04", title: "Classification", text: "A deep neural network (TensorFlow) classifies the astrophysical signal." },
  { step: "05", title: "Modeling", text: "Fit transit models with Batman and sample posteriors with emcee." },
  { step: "06", title: "Confidence & XAI", text: "Calibrate confidence scores and surface explainable reasoning." },
];

const technologies = [
  { name: "Lightkurve", text: "Telescope light-curve retrieval & handling" },
  { name: "TensorFlow", text: "Deep-learning classification models" },
  { name: "PyWavelets", text: "Wavelet-based denoising of noisy signals" },
  { name: "Batman", text: "Analytic transit light-curve modeling" },
  { name: "emcee", text: "MCMC sampling for parameter estimation" },
  { name: "Streamlit", text: "Rapid scientific dashboard prototyping" },
];

const team = [
  { name: "Team Lead", role: "ML & Pipeline Architecture" },
  { name: "Data Scientist", role: "Signal Processing & Modeling" },
  { name: "Frontend Engineer", role: "Visualization & Dashboard" },
  { name: "Domain Expert", role: "Astrophysics & Validation" },
];

function About() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-12 sm:px-6">
      <PageHeader
        eyebrow="About"
        title="About the Project"
        subtitle="AstroLens AI is an ISRO hackathon project for AI-driven exoplanet detection from noisy stellar light curves."
      />

      {/* Problem statement */}
      <section className="glass-card rounded-2xl p-7">
        <div className="flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-orange">
            <Target className="h-5 w-5" />
          </span>
          <h2 className="text-xl font-bold text-foreground">Problem Statement</h2>
        </div>
        <p className="mt-4 text-muted-foreground">
          Space telescopes like TESS and Kepler produce vast volumes of stellar light-curve data
          buried in instrumental and astrophysical noise. Manually identifying genuine planetary
          transits among eclipsing binaries, stellar flares, and false positives is slow and
          error-prone. AstroLens AI automates this discovery pipeline — denoising signals, detecting
          transits, classifying their nature, and estimating planetary parameters with explainable,
          confidence-scored results.
        </p>
      </section>

      {/* Methodology */}
      <section className="mt-8">
        <div className="mb-4 flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-cyan">
            <Workflow className="h-5 w-5" />
          </span>
          <h2 className="text-xl font-bold text-foreground">Methodology</h2>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {methodology.map((m) => (
            <div key={m.step} className="glass-card rounded-2xl p-5 transition-transform hover:-translate-y-1">
              <span className="font-display text-2xl font-bold text-gradient">{m.step}</span>
              <h3 className="mt-2 font-semibold text-foreground">{m.title}</h3>
              <p className="mt-1 text-sm text-muted-foreground">{m.text}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Technologies */}
      <section className="mt-8">
        <div className="mb-4 flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-orange">
            <Boxes className="h-5 w-5" />
          </span>
          <h2 className="text-xl font-bold text-foreground">Technologies Used</h2>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {technologies.map((t) => (
            <div key={t.name} className="glass-card rounded-2xl p-5">
              <h3 className="font-semibold text-accent">{t.name}</h3>
              <p className="mt-1 text-sm text-muted-foreground">{t.text}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Team */}
      <section className="mt-8">
        <div className="mb-4 flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-secondary text-success">
            <Users className="h-5 w-5" />
          </span>
          <h2 className="text-xl font-bold text-foreground">Team</h2>
        </div>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {team.map((p) => (
            <div key={p.name} className="glass-card rounded-2xl p-5 text-center transition-transform hover:-translate-y-1">
              <span className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-gradient-to-br from-orange to-cyan font-display text-lg font-bold text-primary-foreground">
                {p.name.charAt(0)}
              </span>
              <h3 className="mt-3 font-semibold text-foreground">{p.name}</h3>
              <p className="text-xs text-muted-foreground">{p.role}</p>
              <div className="mt-3 flex justify-center gap-2">
                <span className="rounded-lg bg-secondary p-1.5 text-muted-foreground transition-colors hover:text-foreground">
                  <Github className="h-4 w-4" />
                </span>
                <span className="rounded-lg bg-secondary p-1.5 text-muted-foreground transition-colors hover:text-foreground">
                  <Linkedin className="h-4 w-4" />
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
