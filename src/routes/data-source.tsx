import { useRef, useState } from "react";
import { createFileRoute } from "@tanstack/react-router";
import { Satellite, Upload, FlaskConical, Loader2, FileCheck2 } from "lucide-react";
import { toast } from "sonner";
import { PageHeader } from "../components/PageHeader";
import { fetchData, uploadDataset, loadDemoData, type Mission } from "../lib/api";

export const Route = createFileRoute("/data-source")({
  head: () => ({
    meta: [
      { title: "Data Source — AstroLens AI" },
      { name: "description", content: "Fetch live TESS/Kepler light curves, upload your own datasets, or load a demo dataset." },
    ],
  }),
  component: DataSource,
});

function DataSource() {
  const [ticId, setTicId] = useState("");
  const [mission, setMission] = useState<Mission>("TESS");
  const [demo, setDemo] = useState("Known Exoplanet");
  const [loading, setLoading] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFetch = async () => {
    const trimmed = ticId.trim();
    if (!trimmed) return toast.error("Please enter a TIC ID");
    if (!/^\d+$/.test(trimmed)) return toast.error("TIC ID must be a numeric value, e.g. 307210830");
    setLoading("fetch");
    try {
      await fetchData({ ticId, mission });
      toast.success(`Fetched ${mission} data for TIC ${ticId}. View it on the Results page.`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to fetch data. Is the backend running?");
    } finally {
      setLoading(null);
    }
  };

  const handleFile = async (file: File) => {
    const ok = /\.(csv|txt)$/i.test(file.name);
    if (!ok) return toast.error("Only CSV or TXT files are supported");
    setLoading("upload");
    try {
      await uploadDataset(file);
      setFileName(file.name);
      toast.success(`Uploaded ${file.name}`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setLoading(null);
    }
  };

  const handleDemo = async () => {
    setLoading("demo");
    try {
      await loadDemoData(demo);
      toast.success(`Loaded demo: ${demo}. View it on the Results page.`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to load demo data");
    } finally {
      setLoading(null);
    }
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
      <PageHeader
        eyebrow="Ingestion"
        title="Select Data Source"
        subtitle="Choose how AstroLens AI should acquire light-curve data for analysis."
      />

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Live Telescope Data */}
        <div className="glass-card flex flex-col rounded-2xl p-6 transition-transform hover:-translate-y-1">
          <span className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-secondary text-cyan">
            <Satellite className="h-6 w-6" />
          </span>
          <h2 className="text-lg font-semibold text-foreground">Live Telescope Data</h2>
          <p className="mt-1 text-sm text-muted-foreground">Fetch real TESS/Kepler light curves.</p>

          <div className="mt-5 space-y-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-muted-foreground">TIC ID</label>
              <input
                value={ticId}
                onChange={(e) => setTicId(e.target.value)}
                placeholder="e.g. 261136679"
                className="w-full rounded-lg border border-input bg-background/60 px-3 py-2.5 text-sm text-foreground outline-none transition-colors focus:border-ring"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-muted-foreground">Mission</label>
              <select
                value={mission}
                onChange={(e) => setMission(e.target.value as Mission)}
                className="w-full rounded-lg border border-input bg-background/60 px-3 py-2.5 text-sm text-foreground outline-none transition-colors focus:border-ring"
              >
                <option value="TESS">TESS</option>
                <option value="Kepler">Kepler</option>
              </select>
            </div>
          </div>

          <button
            onClick={handleFetch}
            disabled={loading === "fetch"}
            className="mt-auto flex items-center justify-center gap-2 rounded-lg bg-primary px-4 py-3 text-sm font-semibold text-primary-foreground transition-transform hover:scale-[1.02] disabled:opacity-60"
          >
            {loading === "fetch" && <Loader2 className="h-4 w-4 animate-spin" />} Fetch Data
          </button>
        </div>

        {/* Upload Dataset */}
        <div className="glass-card flex flex-col rounded-2xl p-6 transition-transform hover:-translate-y-1">
          <span className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-secondary text-orange">
            <Upload className="h-6 w-6" />
          </span>
          <h2 className="text-lg font-semibold text-foreground">Upload Dataset</h2>
          <p className="mt-1 text-sm text-muted-foreground">Supported formats: CSV, TXT.</p>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) handleFile(f);
            }}
            onClick={() => inputRef.current?.click()}
            className={`mt-5 flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-4 py-8 text-center transition-colors ${
              dragging ? "border-orange bg-orange/10" : "border-border bg-background/40"
            }`}
          >
            {loading === "upload" ? (
              <Loader2 className="h-7 w-7 animate-spin text-orange" />
            ) : fileName ? (
              <FileCheck2 className="h-7 w-7 text-success" />
            ) : (
              <Upload className="h-7 w-7 text-muted-foreground" />
            )}
            <p className="text-sm text-foreground">
              {fileName ?? "Drag & drop or click to browse"}
            </p>
            <input
              ref={inputRef}
              type="file"
              accept=".csv,.txt"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleFile(f);
              }}
            />
          </div>

          <button
            onClick={() => inputRef.current?.click()}
            className="mt-auto rounded-lg border border-border bg-secondary px-4 py-3 text-sm font-semibold text-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
          >
            Upload Dataset
          </button>
        </div>

        {/* Demo Dataset */}
        <div className="glass-card flex flex-col rounded-2xl p-6 transition-transform hover:-translate-y-1">
          <span className="mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-secondary text-success">
            <FlaskConical className="h-6 w-6" />
          </span>
          <h2 className="text-lg font-semibold text-foreground">Demo Dataset</h2>
          <p className="mt-1 text-sm text-muted-foreground">Explore curated example signals.</p>

          <div className="mt-5">
            <label className="mb-1 block text-xs font-medium text-muted-foreground">Dataset</label>
            <select
              value={demo}
              onChange={(e) => setDemo(e.target.value)}
              className="w-full rounded-lg border border-input bg-background/60 px-3 py-2.5 text-sm text-foreground outline-none transition-colors focus:border-ring"
            >
              <option>Known Exoplanet</option>
              <option>Eclipsing Binary</option>
              <option>False Positive</option>
            </select>
          </div>

          <button
            onClick={handleDemo}
            disabled={loading === "demo"}
            className="mt-auto flex items-center justify-center gap-2 rounded-lg bg-primary px-4 py-3 text-sm font-semibold text-primary-foreground transition-transform hover:scale-[1.02] disabled:opacity-60"
          >
            {loading === "demo" && <Loader2 className="h-4 w-4 animate-spin" />} Load Demo Data
          </button>
        </div>
      </div>
    </div>
  );
}
