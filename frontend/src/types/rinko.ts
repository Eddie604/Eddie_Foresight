export type ThemeId = 'polar' | 'aurora' | 'lunar';
export type ColorMode = 'light' | 'dark';
export type ScheduleMode = 'manual' | 'system' | 'scheduled';
export type EmblemQuality = 'high' | 'low' | 'svg' | 'off';
export type ReducedMotionPref = 'system' | 'on' | 'off';

export type EmblemState =
  | 'idle'
  | 'thinking'
  | 'input'
  | 'computing'
  | 'learning'
  | 'observing'
  | 'generating'
  | 'completed'
  | 'verified'
  | 'waiting'
  | 'error';

export type NavPage =
  | 'home'
  | 'lab'
  | 'science'
  | 'research'
  | 'memory'
  | 'growth'
  | 'settings';

export type ModelId = 'tri' | 'probe' | 'court' | 'kernel' | 'rules' | 'transplant';
export type TaskId = 'boundary' | 'switch' | 'pair';

export interface AgentIdentity {
  id: string;
  name: string;
  romanized: string;
  protocol: string;
}

export interface ModelMeta {
  id: ModelId;
  name: string;
  short: string;
  summary: string;
  default: boolean;
}

export interface TaskMeta {
  id: TaskId;
  name: string;
  formula: string;
  summary: string;
  demo_only: boolean;
}

export interface SnapshotPath {
  K: number[];
  M: Array<Array<[number, number, number]>>;
}

export interface ApiMeta {
  agent: AgentIdentity;
  project: string;
  architecture: string;
  credits_budget: number;
  initial_samples: number;
  target_samples: number;
  bound_axes: [number, number];
  models: ModelMeta[];
  tasks: TaskMeta[];
  snapshots: SnapshotPath[];
}

export interface ObservationRecord {
  input: number[];
  price: number;
  label: number;
  left: number;
}

export interface RunResult {
  agent: AgentIdentity;
  model: ModelId;
  round: number;
  terms: Array<[number, number, number]>;
  evidence: number;
  axes: [number, number];
  predictions: number[];
  trace: Record<string, unknown>;
  credits: number;
  observations: ObservationRecord[];
  inputs: number[][];
  demo_only: boolean;
  seed: number;
  task: TaskId;
  labels: number[];
  errors: number;
  initial: Array<[number[], number]>;
}

export interface RunRecord extends RunResult {
  uid: string;
  sessionId: string | null;
  timestamp: string;
  path?: number;
  generation?: number;
  prior?: boolean;
  imported?: boolean;
}

export interface SessionSummary {
  id: string;
  title: string;
  model: ModelId;
  task: TaskId;
  rounds: number;
  lastAccuracy: number;
  updatedAt: string;
  path: number;
  generation: number;
  prior: boolean;
}

export interface StarredItem {
  id: string;
  kind: 'run' | 'snapshot' | 'section';
  label: string;
  sublabel: string;
  payload?: Record<string, unknown>;
}

export interface Preferences {
  theme: ThemeId;
  mode: ColorMode;
  scheduleMode: ScheduleMode;
  dayStartHour: number;
  dayEndHour: number;
  emblemQuality: EmblemQuality;
  reducedMotion: ReducedMotionPref;
  userName: string;
  defaultModel: ModelId;
  defaultTask: TaskId;
  sidebarCollapsed: boolean;
}
