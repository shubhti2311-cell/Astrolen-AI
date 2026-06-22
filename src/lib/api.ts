/**
 * API integration layer for AstroLens AI.
 *
 * Each function maps to a real backend endpoint exposed by the FastAPI
 * service in /backend (see /backend/api/dashboard_routes.py):
 *   POST /analyze            GET /results
 *   GET  /raw-lightcurve     GET /cleaned-lightcurve
 *   GET  /periodogram        GET /transit-curve
 *
 * When VITE_API_BASE_URL is unset, every function falls back to bundled
 * demo data so the UI keeps working during local development/exports.
 */

import {
  rawLightCurve,
  denoisedLightCurve,
  periodogram,
  transitDetection,
  phaseFolded,
  classProbabilities,
  mockClassification,
  mockParameters,
  mockConfidence,
  type Point,
} from "./mock-data";

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export const ENDPOINTS = {
  analyze: "/analyze",
  results: "/results",
  rawLightCurve: "/raw-lightcurve",
  cleanedLightCurve: "/cleaned-lightcurve",
  periodogram: "/periodogram",
  transitCurve: "/transit-curve",
} as const;

export type Mission = "TESS" | "Kepler";

export interface AnalyzeRequest {
  ticId?: string;
  mission?: Mission;
  datasetName?: string;
}

export interface PredictionClass {
  label: string;
  value: number;
  color: string;
}

export interface PeriodogramPoint {
  period: number;
  power: number;
}

export interface TransitPoint extends Point {
  detected: number | null;
}

export interface PhasePoint {
  phase: number;
  flux: number;
}

/** Matches schemas.ClassificationOutput (alias "class" -> .class in JSON). */
export interface BackendClassification {
  class: string;
  probabilities: Record<string, number>;
}

/** Matches schemas.ParametersOutput. */
export interface BackendParameters {
  orbital_period: number;
  transit_duration: number;
  transit_depth: number;
}

/** Matches schemas.ConfidenceOutput. */
export interface BackendConfidence {
  confidence_score: number;
  uncertainty: number;
  signal_to_noise_ratio: number;
}

/** Matches schemas.AnalyzeResponse, returned by POST/GET /analyze and /results. */
interface BackendAnalyzeResponse {
  dataset?: { time: number[]; flux: number[] };
  preprocessing?: { cleaned_flux: number[] };
  transit_detection?: { best_period: number };
  classification?: BackendClassification;
  parameters?: BackendParameters;
  confidence?: BackendConfidence;
}

/** Matches dashboard_routes' GET/POST /periodogram payload. */
interface BackendPeriodogramResponse {
  tic_id?: string;
  periods?: number[];
  power?: number[];
  candidate_periods?: number[];
}

/** Matches dashboard_routes' GET/POST /raw-lightcurve payload. */
interface BackendRawLightCurveResponse {
  time?: number[];
  flux?: number[];
}

/** Matches dashboard_routes' GET/POST /cleaned-lightcurve payload. */
interface BackendCleanedLightCurveResponse {
  time?: number[];
  cleaned_flux?: number[];
}

/** Matches dashboard_routes' GET/POST /transit-curve payload. */
interface BackendTransitCurveResponse {
  parameters?: BackendParameters;
}

export interface AnalysisResults {
  rawLightCurve: Point[];
  cleanedLightCurve: Point[];
  periodogram: PeriodogramPoint[];
  transitCurve: TransitPoint[];
  phaseFolded: PhasePoint[];
  classProbabilities: PredictionClass[];
  classification: BackendClassification | null;
  parameters: BackendParameters | null;
  confidence: BackendConfidence | null;
  ticId: string;
}

class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function delay<T>(value: T, ms = 900): Promise<T> {
  return new Promise((resolve) => setTimeout(() => resolve(value), ms));
}

/** Low-level fetch wrapper: always hits the real backend, never falls back. */
async function requestBackend<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    throw new ApiError(
      "Backend unavailable. Make sure the AstroLens FastAPI server is running and VITE_API_BASE_URL is correct.",
    );
  }

  if (!response.ok) {
    let detail = `Request to ${path} failed`;
    try {
      const body = await response.json();
      if (body?.detail) detail = body.detail;
    } catch {
      // No JSON body on the error response — keep the generic message.
    }
    throw new ApiError(detail, response.status);
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(`Received an empty or invalid response from ${path}.`);
  }
}

/** Falls back to bundled demo data when no backend is configured. */
async function request<T>(
  path: string,
  init: RequestInit | undefined,
  fallback: () => T,
): Promise<T> {
  if (!BASE_URL) {
    return delay(fallback());
  }
  return requestBackend<T>(path, init);
}

// ---------------------------------------------------------------------------
// TIC ID persistence — the backend's /results, /periodogram, /transit-curve,
// /raw-lightcurve and /cleaned-lightcurve endpoints are all scoped to a
// TIC_ID. We remember the last one used on the Data Source page so the
// Results dashboard can request the same target.
// ---------------------------------------------------------------------------

const TIC_ID_STORAGE_KEY = "astrolens:lastTicId";

/** TIC 307210830 = WASP-12b, the backend's known-good "Planet Transit" demo target. */
export const DEFAULT_TIC_ID = "307210830";

export function getStoredTicId(): string {
  if (typeof window === "undefined") return DEFAULT_TIC_ID;
  return window.localStorage.getItem(TIC_ID_STORAGE_KEY) || DEFAULT_TIC_ID;
}

export function setStoredTicId(ticId: string): void {
  if (typeof window === "undefined" || !ticId) return;
  window.localStorage.setItem(TIC_ID_STORAGE_KEY, ticId);
}

// ---------------------------------------------------------------------------
// Derivation helpers — the backend returns scalar orbital parameters and
// base64 plot images for /transit-curve, not chart-ready point arrays, so we
// fold/derive the chart series client-side from the cleaned light curve.
// ---------------------------------------------------------------------------

/** Resamples `time` to `length` points when two backend arrays don't line up
 *  exactly (e.g. cleaned_flux after sigma-clipping has fewer points than the
 *  raw dataset's time array). */
function alignTime(time: number[], length: number): number[] {
  if (time.length === length) return time;
  if (time.length === 0 || length <= 0) return [];
  const ratio = time.length / length;
  return Array.from({ length }, (_, i) => time[Math.min(time.length - 1, Math.round(i * ratio))]);
}

function findEpoch(time: number[], flux: number[]): number {
  let epoch = time[0] ?? 0;
  let minFlux = flux[0] ?? 0;
  for (let i = 1; i < flux.length; i++) {
    if (flux[i] < minFlux) {
      minFlux = flux[i];
      epoch = time[i];
    }
  }
  return epoch;
}

function derivePhaseFolded(time: number[], flux: number[], period: number): PhasePoint[] {
  if (!period || time.length === 0) return [];
  const epoch = findEpoch(time, flux);
  return time.map((t, i) => {
    let phase = ((t - epoch) / period) % 1;
    if (phase > 0.5) phase -= 1;
    if (phase < -0.5) phase += 1;
    return { phase: +phase.toFixed(4), flux: flux[i] };
  });
}

function deriveTransitCurve(
  time: number[],
  flux: number[],
  period: number,
  durationHours: number,
): TransitPoint[] {
  if (!period || time.length === 0) {
    return time.map((t, i) => ({ t, flux: flux[i], detected: null }));
  }
  const epoch = findEpoch(time, flux);
  const halfWindow = (durationHours > 0 ? durationHours / 24 : period * 0.08) / 2;
  return time.map((t, i) => {
    let delta = (t - epoch) % period;
    if (delta > period / 2) delta -= period;
    if (delta < -period / 2) delta += period;
    const inTransit = Math.abs(delta) <= halfWindow;
    return { t, flux: flux[i], detected: inTransit ? flux[i] : null };
  });
}

const CLASS_COLORS: Record<string, string> = {
  "Planet Transit": "var(--orange)",
  "Eclipsing Binary": "var(--cyan)",
  "Stellar Flare": "var(--warning)",
  "False Positive": "var(--muted-foreground)",
};

function deriveClassProbabilities(
  probabilities: Record<string, number> | undefined | null,
): PredictionClass[] {
  if (!probabilities) return [];
  return Object.entries(probabilities)
    .map(([label, value]) => ({
      label,
      value: Math.round(value * 100),
      color: CLASS_COLORS[label] ?? "var(--cyan)",
    }))
    .sort((a, b) => b.value - a.value);
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** POST /analyze — kick off the detection pipeline for a TIC ID. */
export async function analyze(payload: AnalyzeRequest): Promise<{ ok: boolean; ticId: string }> {
  const ticId = (payload.ticId ?? getStoredTicId()).trim();
  await request(
    ENDPOINTS.analyze,
    { method: "POST", body: JSON.stringify({ TIC_ID: ticId }) },
    () => ({ ok: true, ticId }),
  );
  setStoredTicId(ticId);
  return { ok: true, ticId };
}

/**
 * GET /results — full analysis bundle (classification, parameters,
 * confidence, raw + cleaned light curve) for a TIC ID, combined with
 * GET /periodogram for the BLS power spectrum.
 */
export async function getResults(ticId: string = getStoredTicId()): Promise<AnalysisResults> {
  if (!BASE_URL) {
    return delay({
      rawLightCurve,
      cleanedLightCurve: denoisedLightCurve,
      periodogram,
      transitCurve: transitDetection,
      phaseFolded,
      classProbabilities,
      classification: mockClassification,
      parameters: mockParameters,
      confidence: mockConfidence,
      ticId,
    });
  }

  const query = `?TIC_ID=${encodeURIComponent(ticId)}`;
  const [analysis, periodogramRes] = await Promise.all([
    requestBackend<BackendAnalyzeResponse>(`${ENDPOINTS.results}${query}`, { method: "GET" }),
    requestBackend<BackendPeriodogramResponse>(`${ENDPOINTS.periodogram}${query}`, { method: "GET" }),
  ]);

  const rawTime = analysis?.dataset?.time ?? [];
  const rawFlux = analysis?.dataset?.flux ?? [];
  const cleanedFlux = analysis?.preprocessing?.cleaned_flux ?? [];
  const cleanedTime = alignTime(rawTime, cleanedFlux.length);
  const period = analysis?.parameters?.orbital_period ?? analysis?.transit_detection?.best_period ?? 0;
  const durationHours = analysis?.parameters?.transit_duration ?? 0;
  const periods = periodogramRes?.periods ?? [];
  const power = periodogramRes?.power ?? [];

  return {
    rawLightCurve: rawTime.map((t, i) => ({ t, flux: rawFlux[i] })),
    cleanedLightCurve: cleanedTime.map((t, i) => ({ t, flux: cleanedFlux[i] })),
    periodogram: periods.map((period_, i) => ({ period: period_, power: power[i] ?? 0 })),
    transitCurve: deriveTransitCurve(cleanedTime, cleanedFlux, period, durationHours),
    phaseFolded: derivePhaseFolded(cleanedTime, cleanedFlux, period),
    classProbabilities: deriveClassProbabilities(analysis?.classification?.probabilities),
    classification: analysis?.classification ?? null,
    parameters: analysis?.parameters ?? null,
    confidence: analysis?.confidence ?? null,
    ticId,
  };
}

/** GET /raw-lightcurve — unprocessed flux time series. */
export async function getRawLightCurve(ticId: string = getStoredTicId()): Promise<Point[]> {
  if (!BASE_URL) return delay(rawLightCurve);
  const res = await requestBackend<BackendRawLightCurveResponse>(
    `${ENDPOINTS.rawLightCurve}?TIC_ID=${encodeURIComponent(ticId)}`,
    { method: "GET" },
  );
  const time = res?.time ?? [];
  const flux = res?.flux ?? [];
  return time.map((t, i) => ({ t, flux: flux[i] }));
}

/** GET /cleaned-lightcurve — denoised flux time series. */
export async function getCleanedLightCurve(ticId: string = getStoredTicId()): Promise<Point[]> {
  if (!BASE_URL) return delay(denoisedLightCurve);
  const res = await requestBackend<BackendCleanedLightCurveResponse>(
    `${ENDPOINTS.cleanedLightCurve}?TIC_ID=${encodeURIComponent(ticId)}`,
    { method: "GET" },
  );
  const time = res?.time ?? [];
  const flux = res?.cleaned_flux ?? [];
  return time.map((t, i) => ({ t, flux: flux[i] }));
}

/** GET /periodogram — power spectrum used to identify the orbital period. */
export async function getPeriodogram(
  ticId: string = getStoredTicId(),
): Promise<PeriodogramPoint[]> {
  if (!BASE_URL) return delay(periodogram);
  const res = await requestBackend<BackendPeriodogramResponse>(
    `${ENDPOINTS.periodogram}?TIC_ID=${encodeURIComponent(ticId)}`,
    { method: "GET" },
  );
  const periods = res?.periods ?? [];
  const power = res?.power ?? [];
  return periods.map((period, i) => ({ period, power: power[i] ?? 0 }));
}

/**
 * GET /transit-curve — phase-folded transit profile. The backend route only
 * returns fitted scalar parameters (+ a base64 plot), not a point array, so
 * we fold the cleaned light curve client-side using the returned period.
 */
export async function getTransitCurve(ticId: string = getStoredTicId()): Promise<PhasePoint[]> {
  if (!BASE_URL) return delay(phaseFolded);
  const [cleaned, transitRes] = await Promise.all([
    getCleanedLightCurve(ticId),
    requestBackend<BackendTransitCurveResponse>(
      `${ENDPOINTS.transitCurve}?TIC_ID=${encodeURIComponent(ticId)}`,
      { method: "GET" },
    ),
  ]);
  const period = transitRes?.parameters?.orbital_period ?? 0;
  return derivePhaseFolded(
    cleaned.map((p) => p.t),
    cleaned.map((p) => p.flux),
    period,
  );
}

/** Fetch/kick off analysis for a given target (used by the data source page). */
export async function fetchData(params: {
  ticId: string;
  mission: Mission;
}): Promise<{ ok: boolean; ticId: string; mission: Mission }> {
  const ticId = params.ticId.trim();
  await request(
    ENDPOINTS.analyze,
    { method: "POST", body: JSON.stringify({ TIC_ID: ticId }) },
    () => ({ ok: true }),
  );
  setStoredTicId(ticId);
  return { ok: true, ticId, mission: params.mission };
}

/**
 * Upload a user-provided dataset file.
 * The 6 integration endpoints (/analyze, /results, /raw-lightcurve,
 * /cleaned-lightcurve, /periodogram, /transit-curve) don't include a file
 * upload route, so this stays on local demo data even when a backend is
 * configured.
 */
export function uploadDataset(file: File): Promise<{ ok: boolean; name: string; size: number }> {
  return delay({ ok: true, name: file.name, size: file.size });
}

/** Maps each demo option to a TIC ID the backend's dataset service recognizes. */
const DEMO_TIC_IDS: Record<string, string> = {
  "Known Exoplanet": "307210830", // WASP-12b — clear hot-Jupiter transit signal
  "Eclipsing Binary": "123456",
  "False Positive": "999999",
};

/** Load one of the bundled demo datasets by mapping it to a known TIC ID. */
export async function loadDemoData(
  kind: string,
): Promise<{ ok: boolean; kind: string; ticId: string }> {
  const ticId = DEMO_TIC_IDS[kind] ?? DEFAULT_TIC_ID;
  await request(
    ENDPOINTS.analyze,
    { method: "POST", body: JSON.stringify({ TIC_ID: ticId }) },
    () => ({ ok: true }),
  );
  setStoredTicId(ticId);
  return { ok: true, kind, ticId };
}

export { ApiError };
