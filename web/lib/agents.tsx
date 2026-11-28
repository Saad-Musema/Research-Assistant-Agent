import type { AgentKey } from "./run-model";

// Full class names so Tailwind can see them.
export const AGENT_STYLE: Record<
  AgentKey | "supervisor",
  { label: string; role: string; dot: string; text: string }
> = {
  supervisor: { label: "Supervisor", role: "Plans the work and routes it", dot: "bg-supervisor", text: "text-supervisor" },
  planner: { label: "Planner", role: "Splits the question into sub-questions", dot: "bg-supervisor", text: "text-supervisor" },
  librarian: { label: "Librarian", role: "Searches your paper library", dot: "bg-librarian", text: "text-librarian" },
  scout: { label: "Scout", role: "Fetches papers from arXiv", dot: "bg-scout", text: "text-scout" },
  analyst: { label: "Analyst", role: "Compares methods and results", dot: "bg-analyst", text: "text-analyst" },
  writer: { label: "Writer", role: "Drafts the cited brief", dot: "bg-writer", text: "text-writer" },
  critic: { label: "Critic", role: "Checks every claim against its passage", dot: "bg-critic", text: "text-critic" },
  strategist: { label: "Strategist", role: "Proposes falsifiable research directions", dot: "bg-strategist", text: "text-strategist" },
  novelty: { label: "Novelty critic", role: "Checks each direction against prior work", dot: "bg-novelty", text: "text-novelty" },
  experimenter: { label: "Experimenter", role: "Writes the model and training code", dot: "bg-experimenter", text: "text-experimenter" },
  sandbox: { label: "Sandbox", role: "Checks and runs the code in isolation", dot: "bg-sandbox", text: "text-sandbox" },
  results_critic: { label: "Results critic", role: "Judges the numbers against the hypothesis", dot: "bg-results-critic", text: "text-results-critic" },
};

/** Roles shown in the "How it works" strip. */
export const CREW: (keyof typeof AGENT_STYLE)[] = [
  "supervisor",
  "librarian",
  "scout",
  "analyst",
  "writer",
  "critic",
];

export function AgentDot({ agent, className = "" }: { agent: keyof typeof AGENT_STYLE; className?: string }) {
  return (
    <span
      aria-hidden
      className={`inline-block h-2 w-2 shrink-0 rounded-full ${AGENT_STYLE[agent].dot} ${className}`}
    />
  );
}
