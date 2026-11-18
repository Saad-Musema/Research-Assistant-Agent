"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { API_URL, USE_FIXTURES, getHealth } from "@/lib/api";
import { useFetch } from "@/lib/hooks";

const LINKS = [
  { href: "/", label: "Ask" },
  { href: "/runs", label: "Runs" },
  { href: "/library", label: "Library" },
  { href: "/eval", label: "Eval" },
];

export default function Nav() {
  const path = usePathname();
  const health = useFetch(getHealth);
  const active = (href: string) =>
    href === "/" ? path === "/" : path.startsWith(href);

  return (
    <nav
      aria-label="Main"
      className="flex shrink-0 items-center gap-1 border-b border-line bg-surface px-4 py-2 md:sticky md:top-0 md:h-screen md:w-48 md:flex-col md:items-stretch md:gap-0 md:border-b-0 md:border-r md:px-3 md:py-5"
    >
      <div className="mr-3 flex items-center gap-2 px-2 md:mb-5 md:mr-0">
        <span className="inline-block h-2.5 w-2.5 rounded-sm bg-accent" />
        <span className="text-sm font-semibold tracking-tight">Research Crew</span>
      </div>
      <ul className="flex gap-1 md:flex-col">
        {LINKS.map((l) => (
          <li key={l.href}>
            <Link
              href={l.href}
              aria-current={active(l.href) ? "page" : undefined}
              className={`block rounded-md px-2.5 py-1.5 text-sm transition-colors ${
                active(l.href)
                  ? "bg-accent/10 font-medium text-accent"
                  : "text-muted hover:bg-surface-2 hover:text-foreground"
              }`}
            >
              {l.label}
            </Link>
          </li>
        ))}
      </ul>
      <div className="ml-auto hidden px-2 text-xs text-muted md:mt-auto md:ml-0 md:block">
        {USE_FIXTURES ? (
          <span className="rounded bg-warn/15 px-1.5 py-0.5 font-medium text-warn">
            fixtures
          </span>
        ) : (
          <span className="break-all">{API_URL}</span>
        )}
        {health.data && (
          <p className="mt-2 leading-snug">
            {health.data.provider} / {health.data.model}
            <br />
            {health.data.docs} docs, {health.data.chunks} chunks
            {health.data.replay ? " (replay)" : ""}
          </p>
        )}
        {health.error && !USE_FIXTURES && (
          <p className="mt-2 text-bad">API unreachable</p>
        )}
      </div>
    </nav>
  );
}
