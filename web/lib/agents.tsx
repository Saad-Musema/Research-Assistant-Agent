import type { AgentName } from "./types";

// Full class names so Tailwind can see them.
export const AGENT_STYLE: Record<
  AgentName,
  { label: string; dot: string; text: string; border: string; tint: string }
> = {
  supervisor: { label: "Supervisor", dot: "bg-supervisor", text: "text-supervisor", border: "border-l-supervisor", tint: "bg-supervisor/10" },
  librarian: { label: "Librarian", dot: "bg-librarian", text: "text-librarian", border: "border-l-librarian", tint: "bg-librarian/10" },
  scout: { label: "Scout", dot: "bg-scout", text: "text-scout", border: "border-l-scout", tint: "bg-scout/10" },
  analyst: { label: "Analyst", dot: "bg-analyst", text: "text-analyst", border: "border-l-analyst", tint: "bg-analyst/10" },
  writer: { label: "Writer", dot: "bg-writer", text: "text-writer", border: "border-l-writer", tint: "bg-writer/10" },
  critic: { label: "Critic", dot: "bg-critic", text: "text-critic", border: "border-l-critic", tint: "bg-critic/10" },
};

/** Lane for a step's agent; planner and unknown agents fall back to the supervisor. */
export function laneFor(agent: string): AgentName {
  return agent in AGENT_STYLE ? (agent as AgentName) : "supervisor";
}
