/**
 * What the results page needs from the pipeline.
 * This is a proposal: agree on it with the pipeline's developer before connecting it.
 */
export type Results = {
  file_name: string
  rows: Change
  columns: Change
  blanks: Change
  train_rows: number
  test_rows: number
  ranking: Ranking
  files: ResultFile[]
  decisions: Decision[]
  warnings: string[]
}

export type Change = { before: number; after: number }

export type Ranking = {
  metric: string
  /** What the metric means, in one plain sentence. */
  metric_meaning: string
  /** Best first, five at most. Scores go from 0 to 1 and come from the training set only. */
  models: RankedModel[]
  /** The score of the simple guess. */
  baseline: number
  /** The best model's score on the locked test set, measured once. */
  test_score: number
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
  decided_by: 'rule' | 'llm' | 'user'
  /** What the user may switch to. Empty when there is no other sensible choice. */
  alternatives: string[]
}
