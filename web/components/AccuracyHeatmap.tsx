import { fmtFixed, heatShare } from "@/lib/experiment-model";

/**
 * Accuracy after training task i (row) on task j (column), mean over seeds.
 * Tasks not trained yet (upper triangle) are left empty.
 */
export default function AccuracyHeatmap({
  matrix,
  title,
  note,
}: {
  matrix: number[][];
  title: string;
  note?: string;
}) {
  const n = matrix.length;
  const tasks = Array.from({ length: n }, (_, i) => i + 1);
  return (
    <figure className="min-w-0">
      <figcaption className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3">
        <span className="font-mono text-[13px] font-medium">{title}</span>
        {note && <span className="text-xs tabular-nums text-muted">{note}</span>}
      </figcaption>
      <div className="overflow-x-auto thin-scroll">
        <table className="w-full table-fixed border-separate border-spacing-[3px] text-center">
          <caption className="sr-only">
            {`Accuracy matrix for ${title}: rows are the task just trained, columns are the task evaluated.`}
          </caption>
          <thead>
            <tr>
              <td className="w-[3.25rem]" />
              {tasks.map((j) => (
                <th key={j} scope="col" className="pb-0.5 text-[11px] font-medium text-muted">
                  <span className="sr-only">Evaluated on task </span>T{j}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th scope="row" className="pr-1 text-right text-[11px] font-medium text-muted">
                  <span className="sr-only">After training task </span>
                  <span aria-hidden>after </span>T{i + 1}
                </th>
                {row.map((v, j) => {
                  if (j > i || !Number.isFinite(v)) {
                    return (
                      <td
                        key={j}
                        aria-label={`After task ${i + 1}, task ${j + 1}: not shown`}
                        className="h-8 rounded-md border border-dashed border-line"
                      />
                    );
                  }
                  return (
                    <td
                      key={j}
                      aria-label={`After training task ${i + 1}, accuracy on task ${j + 1}: ${fmtFixed(v, 2)}`}
                      style={{
                        background: `color-mix(in srgb, var(--accent) ${heatShare(v)}%, var(--surface-2))`,
                      }}
                      className={`h-8 rounded-md font-mono text-[12px] tabular-nums text-foreground ${
                        i === j ? "ring-1 ring-inset ring-foreground/45" : ""
                      }`}
                    >
                      {fmtFixed(v, 2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </figure>
  );
}

/** Colour key shared by all heatmaps of an experiment. */
export function HeatmapLegend() {
  const stops = [0.5, 0.6, 0.7, 0.8, 0.9, 1];
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-muted" aria-hidden>
      <span className="flex items-center gap-1.5">
        0.5
        <span className="flex overflow-hidden rounded">
          {stops.map((v) => (
            <span
              key={v}
              className="h-3 w-5"
              style={{ background: `color-mix(in srgb, var(--accent) ${heatShare(v)}%, var(--surface-2))` }}
            />
          ))}
        </span>
        1.0
        <span>accuracy</span>
      </span>
      <span className="flex items-center gap-1.5">
        <span className="h-3 w-3 rounded-sm ring-1 ring-inset ring-foreground/45" />
        just trained
      </span>
    </div>
  );
}
