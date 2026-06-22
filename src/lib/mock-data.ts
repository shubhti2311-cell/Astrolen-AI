// Bundled demo light-curve and signal data used as a fallback when no
// backend (VITE_API_BASE_URL) is configured.

export interface Point {
  t: number;
  flux: number;
}

function noise(amp: number) {
  return (Math.random() - 0.5) * amp;
}

// A periodic transit dip embedded in noise.
export const rawLightCurve: Point[] = Array.from({ length: 120 }, (_, i) => {
  const t = i / 12;
  const phase = i % 40;
  const dip = phase >= 18 && phase <= 22 ? -0.012 : 0;
  return { t: +t.toFixed(2), flux: +(1 + dip + noise(0.006)).toFixed(4) };
});

export const denoisedLightCurve: Point[] = rawLightCurve.map((p, i) => {
  const phase = i % 40;
  const dip = phase >= 18 && phase <= 22 ? -0.012 : 0;
  return { t: p.t, flux: +(1 + dip + noise(0.0012)).toFixed(4) };
});

export const periodogram = Array.from({ length: 80 }, (_, i) => {
  const period = +(0.5 + i * 0.2).toFixed(2);
  const peak = Math.abs(period - 12.4) < 0.4 ? 0.9 : 0;
  return { period, power: +(0.08 + peak + Math.random() * 0.06).toFixed(3) };
});

export const transitDetection = rawLightCurve.map((p, i) => {
  const phase = i % 40;
  const isTransit = phase >= 18 && phase <= 22;
  return { t: p.t, flux: p.flux, detected: isTransit ? p.flux : null };
});

export const phaseFolded = Array.from({ length: 100 }, (_, i) => {
  const phase = +(-0.5 + i / 100).toFixed(3);
  const dip = Math.abs(phase) < 0.05 ? -0.012 * (1 - Math.abs(phase) / 0.05) : 0;
  return { phase, flux: +(1 + dip + noise(0.0015)).toFixed(4) };
});

// Labels match the backend's classification_service classes exactly:
// "Planet Transit" | "Eclipsing Binary" | "Stellar Flare" | "False Positive"
export const classProbabilities = [
  { label: "Planet Transit", value: 96, color: "var(--orange)" },
  { label: "Eclipsing Binary", value: 2, color: "var(--cyan)" },
  { label: "False Positive", value: 1, color: "var(--muted-foreground)" },
  { label: "Stellar Flare", value: 1, color: "var(--warning)" },
];

// Fallback classification/parameters/confidence cards, used only when no
// backend (VITE_API_BASE_URL) is configured. Field names mirror the real
// FastAPI /analyze and /results response shapes.
export const mockClassification = {
  class: "Planet Transit",
  probabilities: {
    "Planet Transit": 0.96,
    "Eclipsing Binary": 0.02,
    "False Positive": 0.01,
    "Stellar Flare": 0.01,
  },
};

export const mockParameters = {
  orbital_period: 12.4,
  transit_duration: 3.2,
  transit_depth: 450,
};

export const mockConfidence = {
  confidence_score: 96,
  uncertainty: 0.02,
  signal_to_noise_ratio: 17.2,
};

export const recentActivity = [
  { text: "TESS Dataset analyzed", time: "2 min ago", tone: "cyan" as const },
  { text: "Transit candidate found", time: "11 min ago", tone: "orange" as const },
  { text: "Parameter estimation completed", time: "27 min ago", tone: "success" as const },
  { text: "Kepler light curve denoised", time: "1 hr ago", tone: "cyan" as const },
  { text: "Confidence scoring completed", time: "3 hrs ago", tone: "success" as const },
];
