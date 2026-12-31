import type { ColumnPlan, FeatureIdea, Goal, GoalRequest, Kind, MetricQuestion, PlanRequest, Task } from '../lib/approvals'

/** Made-up questions about the made-up loans.csv. The page labels them as a sample. */
export const sampleGoal: GoalRequest = {
  columns: [
    'loan_id', 'age', 'income', 'loan_amount', 'city', 'employment_type', 'application_date', 'recovery_amount', 'repaid',
  ],
  suggested: {
    task: 'classification',
    target: 'repaid',
    brief: 'Predict whether a customer will repay a loan, at the moment they apply.',
    first_in_dates: null,
  },
  source: 'ai',
  targets: [
    { column: 'repaid', reason: 'It says whether each loan was paid back.' },
    { column: 'loan_amount', reason: 'It could be used to predict how much people borrow.' },
  ],
  warnings: ['Only 22% of the loans were not repaid. The scores will be less certain for them.'],
  unclear_dates: {
    column: 'application_date',
    count: 431,
    example: '06/02/2025',
    as_day: '6 February 2025',
    as_month: '2 June 2025',
  },
}

const column = (kind: Kind, more?: Partial<ColumnPlan>): ColumnPlan => ({
  kind, min: null, max: null, not_future: false, same_spelling: false, order: [], ...more,
})

export function samplePlan(goal: Goal): PlanRequest {
  // With your own data, the pipeline looks at the column. The sample knows the answer.
  const numbers = ['age', 'income', 'loan_amount', 'recovery_amount']
  const found: Task = goal.target && numbers.includes(goal.target) ? 'regression' : 'classification'
  const task = goal.task === 'unknown' ? found : goal.task
  const yesNo = task === 'classification' && goal.target === 'repaid'
  const isFeature = (name: string) => name !== goal.target
  const metric = task === 'classification' ? 'f1_macro' : task === 'regression' ? 'mae' : 'silhouette'
  return {
    goal: { ...goal, task },
    rows: 1200,
    columns: [
      { name: 'loan_id', blank_percent: 0, concern: 'Every value is different, so it is an ID and holds no pattern.' },
      { name: 'age', blank_percent: 3 },
      { name: 'income', blank_percent: 12, missed: `In a quick test, ${task === 'regression' ? 'the average error was 20% bigger' : 'the predictions were clearly worse'} without it.` },
      { name: 'loan_amount', blank_percent: 0 },
      { name: 'city', blank_percent: 0, values: ['Ahmedabad', 'Delhi', 'Jaipur', 'Mumbai', 'Pune', 'Rajkot', 'Surat'] },
      { name: 'employment_type', blank_percent: 2, values: ['Business', 'Freelance', 'Retired', 'Salaried', 'Self-employed'] },
      { name: 'application_date', blank_percent: 0 },
      { name: 'recovery_amount', blank_percent: 0, concern: 'It is only known after a loan has failed, so it gives away the answer.' },
      { name: 'repaid', blank_percent: 0, values: ['No', 'Yes'] },
    ].filter(({ name }) => isFeature(name)),
    spellings: [
      {
        column: 'city',
        changes: [
          { from: 'pune', to: 'Pune' },
          { from: 'SURAT', to: 'Surat' },
          { from: 'Ahmdabad', to: 'Ahmedabad' },
        ],
      },
    ].filter((item) => isFeature(item.column)),
    impossible: [{ column: 'age', limit: 'An age must be between 0 and 120. The file has values such as 290.', count: 3 }].filter(
      (item) => isFeature(item.column),
    ),
    rules: [{ column: 'loan_amount', limit: 'above 0.', count: 2 }].filter((item) => isFeature(item.column)),
    repeated_rows: 14,
    metrics:
      task === 'regression'
        ? ['mae', 'rmse', 'r2']
        : task === 'clustering'
          ? ['silhouette', 'davies_bouldin']
          : yesNo
            ? ['f1_macro', 'balanced_accuracy', 'accuracy', 'recall', 'precision', 'f2', 'f0_5', 'roc_auc', 'average_precision']
            : ['f1_macro', 'balanced_accuracy', 'accuracy'],
    recommended: {
      metric,
      reason:
        task === 'classification'
          ? 'It treats every class as equally important, also when one is rare.'
          : task === 'regression'
            ? 'A few very high values do not dominate it.'
            : 'It measures how well separated the groups are.',
      source: 'ai',
    },
    labels: yesNo ? ['No', 'Yes'] : [],
    suggested: {
      columns: {
        loan_id: column('id'),
        age: column('discrete'),
        income: column('continuous'),
        loan_amount: column('continuous'),
        city: column('nominal'),
        employment_type: column('nominal'),
        application_date: column('date'),
        recovery_amount: column('continuous'),
        repaid: column('binary'),
      },
      exclude: ['loan_id', 'recovery_amount'].filter(isFeature),
      merge_spellings: ['city'].filter(isFeature),
      blank_impossible: ['age'].filter(isFeature),
      use_rules: [],
      drop_repeats: false,
      strategy: task === 'classification' ? 'stratified' : 'random',
      key: null,
      test_size: 0.2,
      model_family: 'unsure',
      worse_mistake: 'none',
      metric,
      positive_label: yesNo ? 'No' : null,
    },
  }
}

export const sampleIdeas: FeatureIdea[] = [
  {
    name: 'loan_amount_per_income',
    how: 'loan_amount divided by income',
    reason: 'A large loan is harder to repay on a small income.',
  },
  {
    name: 'income_minus_loan_amount',
    how: 'income minus loan_amount',
    reason: 'It shows how much room a customer has.',
  },
]

export const sampleMetricQuestion: MetricQuestion = {
  chosen: 'accuracy',
  recommended: 'f1_macro',
  reason: 'Because 78% of the loans were repaid, always answering “repaid” would already look accurate.',
}
