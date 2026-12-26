"use client";

import { createContext, useContext, useEffect, useMemo, useState } from "react";
import { getLibrary } from "./api";
import type { DocMeta } from "./types";

const DocsContext = createContext<Map<string, DocMeta>>(new Map());

/** Library metadata keyed by doc_id (year, authors, path). Best effort: failures leave it empty. */
export function DocsProvider({ children }: { children: React.ReactNode }) {
  const [docs, setDocs] = useState<DocMeta[]>([]);
  useEffect(() => {
    let cancelled = false;
    getLibrary().then(
      (r) => !cancelled && setDocs(r.docs),
      () => {},
    );
    return () => {
      cancelled = true;
    };
  }, []);
  const map = useMemo(() => new Map(docs.map((d) => [d.doc_id, d])), [docs]);
  return <DocsContext.Provider value={map}>{children}</DocsContext.Provider>;
}

export const useDocs = () => useContext(DocsContext);
