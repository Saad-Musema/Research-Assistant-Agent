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
    <div className="overflow-x-auto rounded-lg border border-line">
      <table className="w-full min-w-[640px] text-left text-sm">
        <thead className="bg-surface-2 text-xs uppercase tracking-wide text-muted">
          <tr>
            <th className="px-3 py-2 font-medium">Paper</th>
            <th className="px-3 py-2 font-medium">Method</th>
            <th className="px-3 py-2 font-medium">Data</th>
            <th className="px-3 py-2 font-medium">Result</th>
            <th className="px-3 py-2 font-medium">Evidence</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {rows.map((r, i) => (
            <tr key={`${r.paper}-${i}`} className="align-top">
              <td className="px-3 py-2 font-medium">{r.paper}</td>
              <td className="px-3 py-2">{r.method}</td>
              <td className="px-3 py-2">{r.data}</td>
              <td className="px-3 py-2">{r.result}</td>
              <td className="whitespace-nowrap px-3 py-2">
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
