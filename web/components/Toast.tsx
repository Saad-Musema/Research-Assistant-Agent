"use client";

import { useCallback, useEffect, useState } from "react";

export function useToast() {
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => {
    if (!message) return;
    const id = setTimeout(() => setMessage(null), 5000);
    return () => clearTimeout(id);
  }, [message]);
  const show = useCallback((m: string) => setMessage(m), []);
  const dismiss = useCallback(() => setMessage(null), []);
  return { message, show, dismiss };
}

export default function Toast({
  message,
  onDismiss,
}: {
  message: string | null;
  onDismiss: () => void;
}) {
  if (!message) return null;
  return (
    <div
      role="status"
      className="step-in fixed bottom-5 right-5 z-50 flex max-w-sm items-start gap-3 rounded-lg border border-line bg-surface px-4 py-3 text-sm shadow-lg"
    >
      <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-warn" />
      <span>{message}</span>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss"
        className="ml-2 text-muted hover:text-foreground"
      >
        ×
      </button>
    </div>
  );
}
