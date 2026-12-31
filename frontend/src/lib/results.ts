import type { Task } from './approvals'
import type { Metric } from './metrics'

/** What the results page needs from the pipeline. The backend doesn't send it yet. */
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
  /** One ZIP with every file. Missing in the sample. */
  zip_url?: string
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
  baseline: number
  /** False when no model is better than the simple guess. */
  beats_baseline: boolean
  /** The best model on the locked test set, measured once. Null when it can't be measured. */
  test_score: number | null
  test_baseline: number | null
}

export type RankedModel = { name: string; score: number; spread: number; fit_seconds: number }

export type ResultFile = {
  name: string
  about: string
  /** Set when the file is made for one kind of model only. */
  variant?: ModelKind
  /** Where to download it. Missing in the sample. */
  url?: string
}

export type ModelKind = 'tree' | 'linear'

export type Decision = {
  id: string
  column: string
  chosen: string
  reason: string
  /** Default is a safe choice for an unclear case that AI didn't settle. */
  decided_by: 'rule' | 'llm' | 'default' | 'user'
  /** How sure AI is, from 0 to 1. */
  confidence?: number
  /** What the user may switch to. Empty when there is no other sensible choice. */
  alternatives: string[]
}

/** One round of the user's changes, after running again. */
export type ReviewRound = { changes: { column: string; before: string; after: string }[]; effect: string }

/** Gate C: the user confirms the results, or changes decisions and runs again. */
export type Review = {
  confirmed: boolean
  rounds: ReviewRound[]
  /** Gets the new choices by decision id. */
  onRun: (choices: Record<string, string>) => void
  onUndo: () => void
  onConfirm: () => void
}

export const needsReview = ({ decided_by }: Decision) => decided_by === 'llm' || decided_by === 'default'
