"use client";

import { useMemo, useRef, useState } from "react";
import { getLibrary, ingestArxiv, uploadFiles } from "@/lib/api";
import { arxivUrl } from "@/lib/run-model";
import { useFetch } from "@/lib/hooks";
import type { IngestReport } from "@/lib/types";

function ReportView({ report, onClose }: { report: IngestReport; onClose: () => void }) {
  return (
    <div className="step-in rounded-2xl border border-line bg-surface p-5 text-sm" aria-live="polite">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="eyebrow">Ingest report</h2>
        <button type="button" onClick={onClose} className="text-xs text-muted hover:text-foreground">
          Dismiss
        </button>
      </div>
      <div className="grid gap-5 md:grid-cols-2">
        <div>
          <p className="mb-1.5 text-xs font-medium text-ok">Added ({report.added.length})</p>
          {report.added.length === 0 ? (
            <p className="text-muted">Nothing added.</p>
          ) : (
            <ul className="space-y-1">
              {report.added.map((a) => (
                <li key={a} className="break-all">
                  {a}
                </li>
              ))}
            </ul>
          )}
        </div>
        <div>
          <p className="mb-1.5 text-xs font-medium text-warn">Skipped ({report.skipped.length})</p>
          {report.skipped.length === 0 ? (
            <p className="text-muted">Nothing skipped.</p>
          ) : (
            <ul className="space-y-1">
              {report.skipped.map(([name, why], i) => (
                <li key={`${i}-${name}`} className="break-all">
                  {name} <span className="text-muted">· {why}</span>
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
  const [filter, setFilter] = useState("");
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
  const docs = useMemo(() => {
    const all = lib.data?.docs ?? [];
    const q = filter.trim().toLowerCase();
    return q ? all.filter((d) => `${d.title} ${d.doc_id} ${d.authors.join(" ")}`.toLowerCase().includes(q)) : all;
  }, [lib.data, filter]);
  const total = lib.data?.docs.length ?? 0;
  const chunks = lib.data?.docs.reduce((n, d) => n + d.n_chunks, 0) ?? 0;

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Library</h1>
        <p className="mt-1 text-sm text-muted">
          The papers the Librarian can search{total > 0 && ` · ${total} papers, ${chunks.toLocaleString()} passages`}.
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-[1.4fr_1fr]">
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
          className={`flex flex-col items-center justify-center gap-1.5 rounded-2xl border-2 border-dashed px-6 py-8 text-center transition-colors ${
            dragging ? "border-accent bg-accent/8" : "border-line-strong bg-surface"
          }`}
        >
          <span className="grid h-10 w-10 place-items-center rounded-full bg-surface-2 text-lg text-muted" aria-hidden>
            ↑
          </span>
          <p className="text-sm font-medium">{busy ? "Working…" : "Drop papers here"}</p>
          <p className="text-xs text-muted">PDF, TXT, MD or DOCX</p>
          <button
            type="button"
            disabled={busy}
            onClick={() => fileInput.current?.click()}
            className="mt-2 rounded-lg border border-line bg-background px-3 py-1.5 text-sm font-medium hover:bg-surface-2 disabled:opacity-40"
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
          className="flex flex-col gap-2.5 rounded-2xl border border-line bg-surface p-5"
        >
          <label htmlFor="arxiv-ids" className="text-sm font-medium">
            Fetch from arXiv
          </label>
          <input
            id="arxiv-ids"
            value={ids}
            onChange={(e) => setIds(e.target.value)}
            placeholder="2407.17305, 1612.00796"
            className="rounded-lg border border-line bg-background px-3 py-2 font-mono text-sm placeholder:text-muted"
          />
          <p className="text-xs text-muted">Ids separated by spaces or commas.</p>
          <button
            type="submit"
            disabled={busy || parsedIds.length === 0}
            className="mt-auto self-start rounded-lg bg-accent px-4 py-1.5 text-sm font-medium text-accent-fg disabled:opacity-40"
          >
            {busy ? "Working…" : "Fetch"}
          </button>
        </form>
      </div>

      {problem && (
        <p role="alert" className="rounded-xl border border-bad/30 bg-bad/10 px-4 py-2.5 text-sm text-bad">
          {problem}
        </p>
      )}
      {report && <ReportView report={report} onClose={() => setReport(null)} />}

      {lib.loading && (
        <div className="space-y-2" aria-hidden>
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="skeleton h-12 w-full" />
          ))}
        </div>
      )}
      {lib.error && (
        <p role="alert" className="text-sm text-bad">
          {lib.error.message}
        </p>
      )}
      {lib.data && (
        <section aria-label="Papers" className="rounded-2xl border border-line bg-surface">
          <div className="flex items-center gap-3 border-b border-line px-4 py-3">
            <label htmlFor="lib-filter" className="sr-only">
              Filter papers
            </label>
            <input
              id="lib-filter"
              type="search"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter by title, author or id…"
              className="w-full max-w-sm rounded-lg border border-line bg-background px-3 py-1.5 text-sm placeholder:text-muted"
            />
            <span className="ml-auto text-xs text-muted">
              {docs.length === total ? `${total} papers` : `${docs.length} of ${total}`}
            </span>
          </div>
          {total === 0 ? (
            <p className="px-4 py-12 text-center text-sm text-muted">
              The library is empty. Drop a document above to get started.
            </p>
          ) : docs.length === 0 ? (
            <p className="px-4 py-12 text-center text-sm text-muted">No paper matches “{filter}”.</p>
          ) : (
            <ul className="divide-y divide-line">
              {docs.map((d) => {
                const link = arxivUrl(d.doc_id);
                return (
                  <li key={d.doc_id} className="flex items-start gap-4 px-4 py-3.5">
                    <div className="min-w-0 flex-1">
                      <p className="text-sm font-medium leading-snug">{d.title}</p>
                      <p className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
                        <span className="rounded bg-surface-2 px-1.5 py-0.5 font-medium">
                          {d.origin === "arxiv" ? "arXiv" : "Uploaded"}
                        </span>
                        {d.year && <span>{d.year}</span>}
                        {d.authors.length > 0 && <span>{d.authors.slice(0, 3).join(", ")}</span>}
                        <span className="font-mono">{d.doc_id}</span>
                      </p>
                    </div>
                    <div className="flex shrink-0 items-center gap-3 text-xs text-muted">
                      <span className="tabular-nums">{d.n_chunks} passages</span>
                      {link && (
                        <a
                          href={link}
                          target="_blank"
                          rel="noreferrer noopener"
                          aria-label={`Open ${d.title} on arXiv`}
                          className="hover:text-accent"
                        >
                          ↗
                        </a>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      )}
    </div>
  );
}
