import type { ComparisonRow, Evidence } from "@/lib/types";
import CitationChip from "./CitationChip";

export default function ComparisonTable({
  rows,
  citations,
}: {
  rows: ComparisonRow[];
  citations: Evidence[];
}) {
  if (rows.length === 0) return null;
  const byEid = new Map(citations.map((c) => [c.eid, c]));
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-[13px] leading-relaxed">
        <thead className="text-xs text-muted">
          <tr className="border-b border-line">
            <th className="py-2 pr-3 font-medium">Paper</th>
            <th className="px-3 py-2 font-medium">Method</th>
            <th className="px-3 py-2 font-medium">Data</th>
            <th className="px-3 py-2 font-medium">Result</th>
            <th className="py-2 pl-3 font-medium">Evidence</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map((r, i) => (
            <tr key={`${r.paper}-${i}`} className="align-top">
              <td className="w-40 py-3 pr-3 font-medium">{r.paper}</td>
              <td className="px-3 py-3 text-foreground/85">{r.method}</td>
              <td className="px-3 py-3 text-foreground/85">{r.data}</td>
              <td className="px-3 py-3 text-foreground/85">{r.result}</td>
              <td className="w-28 py-3 pl-3">
                {r.eids.map((e) => (
                  <CitationChip key={e} eid={e} evidence={byEid.get(e)} />
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
