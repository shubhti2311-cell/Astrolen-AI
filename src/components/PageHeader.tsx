import type { ReactNode } from "react";

export function PageHeader({
  eyebrow,
  title,
  subtitle,
  children,
}: {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  children?: ReactNode;
}) {
  return (
    <div className="mb-10 animate-[fade-in_0.5s_ease-out]">
      {eyebrow && (
        <span className="mb-2 inline-block rounded-full border border-border bg-secondary/60 px-3 py-1 text-xs font-medium uppercase tracking-widest text-accent">
          {eyebrow}
        </span>
      )}
      <h1 className="text-3xl font-bold text-foreground sm:text-4xl">{title}</h1>
      {subtitle && <p className="mt-3 max-w-2xl text-muted-foreground">{subtitle}</p>}
      {children}
    </div>
  );
}
