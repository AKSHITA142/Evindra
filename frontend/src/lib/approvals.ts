/**
 * What the approval screens need from the pipeline, and what they send back.
 * Mirrors backend/pipeline/web.py and the answers in backend/app/schemas.py.
 */
import type { Intake } from './jobs'
import type { Metric } from './metrics'
import type { Reviewed } from './results'

export type Task = 'classification' | 'regression' | 'clustering'

export type Goal = {
  /** Unknown lets the pipeline work it out from the target column. */
  task: Task | 'unknown'
  target: string | null
  brief: string
  /** The order in dates such as 06/02/2025. Null when nobody has chosen, or no date is unclear. */
  first_in_dates: 'day' | 'month' | null
}

export type GoalRequest = {
  columns: string[]
  suggested: Goal
  source: 'ai' | 'rule'
  /** Something to know first, such as that AI can't be reached. */
  note?: string | null
  /** What each column would be used for when it is the one to predict. */
  detected?: Record<string, Task>
  targets: { column: string; reason: string }[]
  /** Problems with the suggested target, such as a rare class. */
  warnings: string[]
  /** Set when dates can be read in two ways. */
  unclear_dates: { column: string; count: number; example: string; as_day: string; as_month: string } | null
}

export type Kind = 'discrete' | 'continuous' | 'binary' | 'nominal' | 'ordinal' | 'date' | 'id' | 'text' | 'metadata'

/** How one column is read. */
export type ColumnPlan = {
  kind: Kind
  /** Numbers outside these limits become blank. */
  min: number | null
  max: number | null
  /** Dates in the future become blank. */
  not_future: boolean
  /** "Pune" and "PUNE " become the same. */
  same_spelling: boolean
  /** Lowest first. Only for ordinal columns. */
  order: string[]
}

export type Plan = {
  columns: Record<string, ColumnPlan>
  exclude: string[]
  /** Names of the columns whose suggestions are accepted. */
  merge_spellings: string[]
  blank_impossible: string[]
  use_rules: string[]
  drop_repeats: boolean
  strategy: 'random' | 'stratified' | 'time' | 'group'
  /** The date or group column of the split. */
  key: string | null
  test_size: number
  model_family: Intake['model_family']
  worse_mistake: Intake['worse_mistake']
  metric: Metric
  positive_label: string | null
}

export type PlanRequest = {
  goal: Goal & { task: Task }
  rows: number
  /** What was already cleaned, and what looks odd. */
  notes?: string[]
  split_notes?: string[]
  columns: {
    name: string
    blank_percent: number
    /** The values of a column with only a few different ones. */
    values?: string[]
    /** Why the user should look at this column. */
    concern?: string
    /** What leaving it out would cost. Only for columns that clearly help. */
    missed?: string
  }[]
  spellings: { column: string; changes: { from: string; to: string }[] }[]
  impossible: { column: string; limit: string; count: number }[]
  rules: { column: string; limit: string; count: number }[]
  repeated_rows: number
  metrics: Metric[]
  recommended: { metric: Metric; reason: string; source: 'ai' | 'rule' }
  /** The two answers of a yes-or-no target. Empty otherwise. */
  labels: string[]
  suggested: Plan
}

export type FeatureIdea = { name: string; how: string; reason: string }

export type MetricQuestion = { chosen: Metric; recommended: Metric; reason: string }

/** The one thing the pipeline is waiting for. */
export type Question = {
  id: string
  /** Why the last answer was not possible. */
  error: string | null
} & (
  | { kind: 'goal'; data: GoalRequest }
  | { kind: 'plan'; data: PlanRequest }
  | { kind: 'columns'; data: { ideas: FeatureIdea[] } }
  | { kind: 'score'; data: MetricQuestion }
  | { kind: 'review'; data: Reviewed & { can_undo: boolean } }
)

/** The user's answer to which mistake is worse decides the score, as in the pipeline. */
export function recommendedMetric({ recommended }: PlanRequest, worse: Plan['worse_mistake']): PlanRequest['recommended'] {
  if (worse === 'missed_positive') {
    return { metric: 'f2', reason: 'You said a miss is worse, and this score gives misses more weight.', source: 'rule' }
  }
  if (worse === 'false_alarm') {
    return { metric: 'precision', reason: 'You said a false alarm is worse, and this score counts them most.', source: 'rule' }
  }
  return recommended
}

/** The first thing that still has to be answered, or null when the plan is complete. */
export function planProblem(plan: Plan, request: PlanRequest): string | null {
  const used = request.columns.filter(({ name }) => name !== plan.key && !plan.exclude.includes(name))
  if (used.length === 0) return 'Keep at least one column for the model to learn from.'
  for (const { name } of used) {
    const { kind, min, max, order } = plan.columns[name]
    if (kind === 'ordinal' && new Set(order).size < 2) return `${name} can’t have an order, because it has too many different values. Choose another kind.`
    if ((kind === 'discrete' || kind === 'continuous') && min !== null && max !== null && min > max) {
      return `The lowest value of ${name} is above its highest value.`
    }
  }
  if ((plan.strategy === 'time' || plan.strategy === 'group') && !plan.key) {
    return plan.strategy === 'time' ? 'Choose the date column for the split.' : 'Choose the group column for the split.'
  }
  return null
}
