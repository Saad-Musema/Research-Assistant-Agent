import type { BriefStatus } from "@/lib/types";

const STYLE: Record<BriefStatus, string> = {
  supported: "bg-ok/15 text-ok",
  partial: "bg-warn/15 text-warn",
  refused: "bg-off/15 text-off",
};

export default function StatusBadge({ status }: { status: BriefStatus | string | null }) {
  if (!status) return <span className="text-muted">-</span>;
  const cls = STYLE[status as BriefStatus] ?? "bg-off/15 text-off";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ${cls}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {status}
    </span>
  );
}
