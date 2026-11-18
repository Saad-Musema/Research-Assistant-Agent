"use client";

import { useRef, useState } from "react";
import { getLibrary, ingestArxiv, uploadFiles } from "@/lib/api";
import { useFetch } from "@/lib/hooks";
import type { IngestReport } from "@/lib/types";

function ReportView({ report }: { report: IngestReport }) {
  return (
    <div className="rounded-xl border border-line bg-surface p-4 text-sm shadow-sm" aria-live="polite">
      <h2 className="mb-2 font-semibold">Ingest report</h2>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <p className="mb-1 text-xs uppercase tracking-wide text-ok">Added ({report.added.length})</p>
          {report.added.length === 0 ? (
            <p className="text-muted">Nothing added.</p>
          ) : (
            <ul className="list-disc pl-5">
              {report.added.map((a) => (
                <li key={a} className="break-all">{a}</li>
              ))}
            </ul>
          )}
        </div>
        <div>
          <p className="mb-1 text-xs uppercase tracking-wide text-warn">Skipped ({report.skipped.length})</p>
          {report.skipped.length === 0 ? (
            <p className="text-muted">Nothing skipped.</p>
          ) : (
            <ul className="list-disc pl-5">
              {report.skipped.map(([name, why], i) => (
                <li key={`${i}-${name}`} className="break-all">
                  {name} <span className="text-muted">- {why}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  );
}

export default function LibraryPage() {
  const lib = useFetch(getLibrary);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [report, setReport] = useState<IngestReport | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [ids, setIds] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);

  async function run(job: () => Promise<IngestReport>) {
    setBusy(true);
    setProblem(null);
    try {
      setReport(await job());
      lib.reload();
    } catch (e) {
      setProblem(e instanceof Error ? e.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }

  const onFiles = (list: FileList | null) => {
    const files = list ? Array.from(list) : [];
    if (files.length) void run(() => uploadFiles(files));
  };

  const parsedIds = ids.split(/[\s,]+/).filter(Boolean);

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight">Library</h1>
        <p className="text-sm text-muted">Documents the Librarian can search.</p>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            onFiles(e.dataTransfer.files);
          }}
          className={`flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed p-6 text-center text-sm transition-colors ${
            dragging ? "border-accent bg-accent/10" : "border-line bg-surface"
          }`}
        >
          <p>Drop PDF, TXT, MD or DOCX files here</p>
          <button
            type="button"
            disabled={busy}
            onClick={() => fileInput.current?.click()}
            className="rounded-lg border border-line px-3 py-1.5 font-medium hover:bg-surface-2 disabled:opacity-40"
          >
            Choose files
          </button>
          <input
            ref={fileInput}
            type="file"
            multiple
            accept=".pdf,.txt,.md,.docx"
            className="sr-only"
            aria-label="Upload files"
            onChange={(e) => {
              onFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (parsedIds.length) void run(() => ingestArxiv(parsedIds));
          }}
          className="flex flex-col gap-2 rounded-xl border border-line bg-surface p-4"
        >
          <label htmlFor="arxiv-ids" className="text-sm font-medium">
            Fetch from arXiv
          </label>
          <input
            id="arxiv-ids"
            value={ids}
            onChange={(e) => setIds(e.target.value)}
            placeholder="arXiv ids, separated by spaces or commas"
            className="rounded-lg border border-line bg-background px-3 py-1.5 font-mono text-sm placeholder:font-sans placeholder:text-muted"
          />
          <button
            type="submit"
            disabled={busy || parsedIds.length === 0}
            className="self-start rounded-lg bg-accent px-3 py-1.5 text-sm font-medium text-white disabled:opacity-40 dark:text-black"
          >
            {busy ? "Working..." : "Fetch"}
          </button>
        </form>
      </div>

      {problem && (
        <p role="alert" className="rounded-lg border border-bad/30 bg-bad/10 px-4 py-2 text-sm text-bad">
          {problem}
        </p>
      )}
      {report && <ReportView report={report} />}

      {lib.loading && <p className="text-sm text-muted">Loading...</p>}
      {lib.error && (
        <p role="alert" className="text-sm text-bad">
          {lib.error.message}
        </p>
      )}
      {lib.data && (
        <div className="overflow-x-auto rounded-xl border border-line bg-surface shadow-sm">
          <table className="w-full min-w-[560px] text-left text-sm">
            <thead className="bg-surface-2 text-xs uppercase tracking-wide text-muted">
              <tr>
                <th className="px-4 py-2 font-medium">Title</th>
                <th className="px-4 py-2 font-medium">Origin</th>
                <th className="px-4 py-2 font-medium">Year</th>
                <th className="px-4 py-2 text-right font-medium">Chunks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {lib.data.docs.length === 0 && (
                <tr>
                  <td colSpan={4} className="px-4 py-8 text-center text-muted">
                    The library is empty. Upload a document to get started.
                  </td>
                </tr>
              )}
              {lib.data.docs.map((d) => (
                <tr key={d.doc_id}>
                  <td className="px-4 py-2.5">
                    <div className="font-medium">{d.title}</div>
                    <div className="font-mono text-xs text-muted">{d.doc_id}</div>
                  </td>
                  <td className="px-4 py-2.5">
                    <span className="rounded bg-surface-2 px-1.5 py-0.5 text-xs">
                      {d.origin === "arxiv" ? "arXiv" : "file"}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 tabular-nums">{d.year ?? "-"}</td>
                  <td className="px-4 py-2.5 text-right tabular-nums">{d.n_chunks}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
