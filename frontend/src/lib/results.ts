import type { Task } from './approvals'
import type { Metric } from './metrics'

/** What the results page needs. Made by describe() in backend/pipeline/web.py. */
export type Results = {
  file_name: string
  task: Task
  rows: Change
  columns: Change
  blanks: Change
  train_rows: number
  test_rows: number
  ranking: Ranking
  /** Test rows in each group, when the goal is to find groups. */
  group_sizes?: number[]
  files: ResultFile[]
  /** The kind of files that the best model was trained on. Missing in older results. */
  best_kind?: ModelKind
  /** What to try next with the best model. Missing in older results. */
  improve?: Improve | null
  decisions: Decision[]
  warnings: string[]
  /** Where the best model is wrong. */
  errors: string[]
}

export type Change = { before: number; after: number }

export type Ranking = {
  metric: Metric
  /** Best first, five at most. These scores come from the training set only. */
  models: RankedModel[]
  /** The same score for a simple guess, or for shuffled data when finding groups. */
  baseline: number | null
  /** False when no model is better than the simple guess. */
  beats_baseline: boolean
  /** The best model on the locked test set, measured once. Null when it can't be measured. */
  test_score: number | null
  test_baseline: number | null
}

export type Improve = {
  model: string
  /** The training file that this model needs. */
  file: string
  settings: { name: string; label: string; about: string; best: string; tested: boolean; next: string }[]
  tips: string[]
}

export type RankedModel = { name: string; score: number; spread: number; fit_seconds: number }

export type ResultFile = {
  name: string
  about: string
  /** Set when the file is made for one kind of model only. */
  variant?: ModelKind
}

export type ModelKind = 'tree' | 'linear'

export type Decision = {
  id: string
  column: string
  /** The value of one of the options. */
  chosen: string
  reason: string
  /** Exactly what was used, such as the value that fills the blanks. */
  value?: string
  /** Default is a safe choice for an unclear case that AI didn't settle. */
  decided_by: 'rule' | 'llm' | 'default' | 'user'
  /** How sure AI is, from 0 to 1. */
  confidence?: number
  /** Everything that is possible here, with the chosen one. */
  options: { value: string; label: string }[]
}

/** One round of the user's changes, after running again. */
export type ReviewRound = { changes: { column: string; before: string; after: string }[]; effect: string }

/** The results together with what the user changed after seeing them. */
export type Reviewed = { results: Results; rounds: ReviewRound[] }

/** Gate C: the user confirms the results, or changes decisions and runs again. */
export type Review = {
  confirmed: boolean
  rounds: ReviewRound[]
  can_undo: boolean
  /** Gets the new choices by decision id. */
  onRun: (choices: Record<string, string>) => void
  onUndo: () => void
  onConfirm: () => void
}

export const needsReview = ({ decided_by }: Decision) => decided_by === 'llm' || decided_by === 'default'

export const optionLabel = ({ options }: Decision, value: string) => options.find((option) => option.value === value)?.label ?? value
