# AstroLens AI

AI-powered platform for detecting exoplanets from noisy TESS/Kepler light-curve
data. Upload datasets or fetch telescope data, analyze signals, detect transit
events, classify astrophysical phenomena, estimate parameters, and visualize
results — all inside an immersive, space-themed interface.

## Tech Stack

- **React 19** + **TypeScript**
- **Vite** build tooling
- **TanStack Start / Router** (type-safe, file-based routing + SSR)
- **TanStack Query** (data fetching, loading & error states)
- **Tailwind CSS v4** (design system + glassmorphism)
- **Recharts** (scientific light-curve / periodogram charts)
- **Lucide React** (icons), **Sonner** (toasts)

## Getting Started

```bash
npm install
npm run dev
```

The app starts on the Vite dev server (printed in the terminal).

### Available scripts

| Script            | Description                       |
| ----------------- | --------------------------------- |
| `npm run dev`     | Start the development server      |
| `npm run build`   | Production build                  |
| `npm run preview` | Preview the production build      |
| `npm run lint`    | Run ESLint                        |

## Backend Integration

The UI ships with bundled demo data so it runs with zero backend setup. To
connect a real backend, set the base URL in a `.env` file (see `.env.example`):

```
VITE_API_BASE_URL=https://your-backend.example.com
```

When set, the API layer in `src/lib/api.ts` calls these endpoints:

| Method | Endpoint              | Purpose                                |
| ------ | --------------------- | -------------------------------------- |
| POST   | `/analyze`            | Run the detection pipeline             |
| GET    | `/results`            | Full analysis bundle                   |
| GET    | `/raw-lightcurve`     | Unprocessed flux time series           |
| GET    | `/cleaned-lightcurve` | Denoised flux time series              |
| GET    | `/periodogram`        | Power spectrum for the orbital period  |
| GET    | `/transit-curve`      | Phase-folded transit profile           |

All requests include loading and error handling out of the box.

## Project Structure

```
src/
  components/    Reusable UI (Navbar, StarField, CosmicStar, PageHeader, ui/)
  lib/           API integration layer (api.ts), demo data, utilities
  routes/        File-based pages (index, dashboard, data-source,
                 analysis, results, about)
  styles.css     Tailwind v4 theme + animations
public/          Static assets (robots.txt, etc.)
```
