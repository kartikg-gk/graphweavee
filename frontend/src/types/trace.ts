/** What the canvas draws. Everything here is shown somewhere on screen. */
export type EntityType =
  | "PR" | "Commit" | "Ticket" | "File" | "Document"
  | "Person" | "Team" | "Repo" | "Service" | "Library" | "Tool";

/** What the inspector lists about a node, all of it optional. */
export interface NodeDetails {
  subtitle?: string;
  snippet?: string;
  summaryText?: string;
  sourceUrl?: string;
  scoreGraph?: number;
  connections?: number;
  linkedSeed?: boolean;
  recency?: number;
  ageDays?: number | null;
}

export interface TraceNode {
  id: string;
  type: EntityType;
  label: string;
  /** Lit: part of the answer's path rather than its surroundings. */
  active: boolean;
  position: { x: number; y: number };
  score?: number;
  similarity?: number;
  meta?: NodeDetails;
}

export interface TraceEdge {
  id: string;
  relation?: string;
  source: string;
  target: string;
  active: boolean;
  confidence: number;
}

export interface TraceState {
  id: string;
  traceId?: string | null;
  query: string;
  context?: string;
  graph: { nodes: TraceNode[]; edges: TraceEdge[] };
}
