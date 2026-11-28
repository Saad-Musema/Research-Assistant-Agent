import type { VerdictTone, VerdictView } from "@/lib/experiment-model";

const PILL: Record<VerdictTone, string> = {
  ok: "bg-ok/12 text-ok",
  bad: "bg-bad/12 text-bad",
  neutral: "bg-off/15 text-off",
  warn: "bg-warn/12 text-warn",
  fail: "border border-bad/60 text-bad",
  accent: "bg-accent/12 text-accent",
};

// A distinct shape per tone so the verdict never depends on colour alone.
function Mark({ tone, size }: { tone: VerdictTone; size: number }) {
  const common = { width: size, height: size, viewBox: "0 0 12 12", fill: "none", "aria-hidden": true } as const;
  const stroke = { stroke: "currentColor", strokeWidth: 1.7, strokeLinecap: "round", strokeLinejoin: "round" } as const;
  switch (tone) {
    case "ok":
      return (
        <svg {...common}>
          <path d="M2.5 6.3l2.3 2.3 4.7-5" {...stroke} />
        </svg>
      );
    case "bad":
      return (
        <svg {...common}>
          <path d="M3 3l6 6M9 3l-6 6" {...stroke} />
        </svg>
      );
    case "neutral":
      return (
        <svg {...common}>
          <path d="M2.5 6h7" {...stroke} />
        </svg>
      );
    case "warn":
      return (
        <svg {...common}>
          <path d="M6 2.2L10.4 9.6H1.6L6 2.2zM6 5.2v2M6 8.4v.1" {...stroke} />
        </svg>
      );
    case "fail":
      return (
        <svg {...common}>
          <circle cx="6" cy="6" r="4.2" {...stroke} />
          <path d="M4.4 4.4l3.2 3.2M7.6 4.4L4.4 7.6" {...stroke} />
        </svg>
      );
    default:
      return <span className="pulse-dot h-1.5 w-1.5 rounded-full bg-current" />;
  }
}

/**
 * The experiment outcome: Supported, Refuted, Inconclusive, Invalid or Failed.
 * `compact` renders only the pill (lists, cards); otherwise the caveat or reason sits under it.
 */
export default function VerdictBadge({
  view,
  seeds = 3,
  compact = false,
  large = false,
}: {
  view: VerdictView;
  seeds?: number;
  compact?: boolean;
  large?: boolean;
}) {
  const pill = (
    <span
      data-verdict={view.key}
      className={`inline-flex items-center gap-1.5 rounded-full font-medium ${PILL[view.tone]} ${
        large ? "px-3.5 py-1 text-sm font-semibold" : "px-2.5 py-0.5 text-xs"
      }`}
    >
      <Mark tone={view.tone} size={large ? 14 : 12} />
      {view.label}
    </span>
  );
  if (compact) return pill;
  return (
    <div className="min-w-0">
      {pill}
      {view.hasPower && (
        <p className="mt-1.5 text-xs text-muted">
          {seeds} seeds <span aria-hidden>·</span> low statistical power
        </p>
      )}
      {view.reason && (
        <p className="mt-2 border-l-2 border-line-strong pl-2.5 text-[13px] leading-relaxed text-muted">
          {view.reason}
        </p>
      )}
    </div>
  );
}
