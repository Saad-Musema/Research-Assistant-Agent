"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { USE_FIXTURES, getHealth } from "@/lib/api";
import { useFetch } from "@/lib/hooks";

const LINKS = [
  { href: "/", label: "Ask" },
  { href: "/runs", label: "Runs" },
  { href: "/plans", label: "Plans" },
  { href: "/experiments", label: "Experiments" },
  { href: "/library", label: "Library" },
  { href: "/eval", label: "Eval" },
];

export default function Nav() {
  const path = usePathname();
  const health = useFetch(getHealth);
  const active = (href: string) => (href === "/" ? path === "/" : path.startsWith(href));
  const h = health.data;

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-background/85 backdrop-blur">
      <nav
        aria-label="Main"
        className="mx-auto flex h-14 w-full max-w-[1400px] items-center gap-2 px-4 md:px-8"
      >
        <Link href="/" className="mr-4 flex items-center gap-2.5">
          <span className="grid h-6 w-6 place-items-center rounded-md bg-accent text-accent-fg">
            <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden>
              <circle cx="4" cy="4" r="1.7" fill="currentColor" />
              <circle cx="10" cy="4" r="1.7" fill="currentColor" />
              <circle cx="7" cy="10" r="1.7" fill="currentColor" />
              <path d="M4 4l3 6 3-6" stroke="currentColor" strokeWidth="1" opacity=".6" />
            </svg>
          </span>
          <span className="text-[15px] font-semibold tracking-tight">Research Crew</span>
        </Link>
        <ul className="flex items-center gap-0.5">
          {LINKS.map((l) => (
            <li key={l.href}>
              <Link
                href={l.href}
                aria-current={active(l.href) ? "page" : undefined}
                className={`rounded-md px-3 py-1.5 text-sm transition-colors ${
                  active(l.href)
                    ? "bg-surface-2 font-medium text-foreground"
                    : "text-muted hover:bg-surface-2 hover:text-foreground"
                }`}
              >
                {l.label}
              </Link>
            </li>
          ))}
        </ul>
        <div className="ml-auto flex items-center gap-3 text-xs text-muted">
          {USE_FIXTURES && (
            <span className="rounded-full bg-warn/15 px-2 py-0.5 font-medium text-warn">
              demo data
            </span>
          )}
          {h && (
            <span className="hidden items-center gap-1.5 lg:flex">
              <span className="h-1.5 w-1.5 rounded-full bg-ok" />
              <span className="max-w-[260px] truncate font-mono">{h.model}</span>
              <span aria-hidden>·</span>
              <span>{h.docs} papers</span>
              {h.replay && (
                <span className="rounded bg-surface-2 px-1.5 py-0.5">replay</span>
              )}
            </span>
          )}
          {health.error && !USE_FIXTURES && (
            <span className="flex items-center gap-1.5 text-bad">
              <span className="h-1.5 w-1.5 rounded-full bg-bad" />
              API unreachable
            </span>
          )}
        </div>
      </nav>
    </header>
  );
}
