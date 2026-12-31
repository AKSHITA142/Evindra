import type { Decision, ModelKind, ResultFile, Results } from '../lib/results'
import { loanImprove } from './sampleImprove'

type Sample = Omit<Decision, 'options'> & { alternatives: string[] }

const decisions = (samples: Sample[]): Decision[] =>
  samples.map(({ alternatives, ...decision }) => ({
    ...decision,
    options: [decision.chosen, ...alternatives].map((option) => ({ value: option, label: option })),
  }))

/** The files the pipeline saves. Finding groups has the same files. */
const files = (train: string, test: string, best: ModelKind): ResultFile[] => {
  const other = best === 'tree' ? 'linear' : 'tree'
  return [
    { name: 'final_train.csv', about: `${train} rows to train a model`, variant: best },
    { name: 'final_test.csv', about: `${test} rows to check it at the end`, variant: best },
    { name: `train_${other}.csv`, about: `${train} rows to train a model`, variant: other },
    { name: `test_${other}.csv`, about: `${test} rows to check it at the end`, variant: other },
    { name: 'model.joblib', about: 'The best model, trained and ready to use' },
    { name: 'test_predictions.csv', about: 'What the best model says for each test row' },
    { name: 'report.html', about: 'Every decision and its reason' },
    { name: 'pipeline.joblib', about: 'The saved steps, for new data' },
    { name: 'schema.json', about: 'Every column, its type and order' },
  ]
}

/** Made-up results for made-up files. The pages label them as a sample. */
export const loanResults: Results = {
  file_name: 'loans.csv',
  task: 'classification',
  rows: { before: 1200, after: 1186 },
  columns: { before: 9, after: 20 },
  blanks: { before: 197, after: 0 },
  train_rows: 948,
  test_rows: 238,
  ranking: {
    metric: 'f1_macro',
    baseline: 0.44,
    beats_baseline: true,
    test_score: 0.8,
    test_baseline: 0.44,
    models: [
      { name: 'Gradient boosting', score: 0.81, spread: 0.02, fit_seconds: 1.2 },
      { name: 'Random forest', score: 0.8, spread: 0.03, fit_seconds: 2.4 },
      { name: 'Extra trees', score: 0.78, spread: 0.03, fit_seconds: 1.9 },
      { name: 'Linear model', score: 0.76, spread: 0.02, fit_seconds: 0.3 },
      { name: 'Support vector machine', score: 0.74, spread: 0.04, fit_seconds: 0.8 },
    ],
  },
  files: files('948', '238', 'tree'),
  best_kind: 'tree',
  improve: loanImprove,
  decisions: decisions([
    {
      id: 'income-extreme',
      column: 'income',
      chosen: 'Keep the very high values',
      reason: 'Six incomes are far above the rest. They could be real, because the same people asked for large loans.',
      decided_by: 'llm',
      confidence: 0.78,
      alternatives: ['Pull them back to a limit'],
    },
    {
      id: 'employment-order',
      column: 'employment_type',
      chosen: 'Make one yes-or-no column for each of the 5 values',
      value: 'Columns for salaried, self-employed, business, student, retired.',
      reason: 'Values such as “salaried” and “self-employed” have no clear order from low to high.',
      decided_by: 'llm',
      confidence: 0.91,
      alternatives: ['Use numbers in an order'],
    },
    {
      id: 'boosting-settings',
      column: 'Gradient boosting',
      chosen: 'Use the settings tuned by AI',
      value: 'Learning rate 0.05, Rounds 250, Class weights balanced, Leaves 15',
      reason: 'They scored slightly better than the standard settings on the training set.',
      decided_by: 'llm',
      alternatives: ['Use the standard settings'],
    },
    {
      id: 'score',
      column: 'Score that ranks the models',
      chosen: 'Macro-F1',
      reason: 'You approved this score in the plan.',
      decided_by: 'user',
      alternatives: ['Balanced accuracy', 'F2', 'ROC AUC'],
    },
    {
      id: 'recovery-drop',
      column: 'recovery_amount',
      chosen: 'Leave this column out',
      reason: 'It is only known after a loan has failed, so it gives away the answer. You approved this.',
      decided_by: 'user',
      alternatives: [],
    },
    {
      id: 'income-blanks',
      column: 'income',
      chosen: 'Fill blanks with the median, and mark which were blank',
      value: '142 blanks become 48,500.',
      reason: '12% of the values are missing, and the values are uneven.',
      decided_by: 'rule',
      alternatives: ['Fill blanks with the mean', 'Leave this column out'],
    },
    {
      id: 'age-blanks',
      column: 'age',
      chosen: 'Fill blanks with the median',
      value: '36 blanks become 37.',
      reason: '3% of the values are missing. This includes three impossible ages, such as 290, that were made blank.',
      decided_by: 'rule',
      alternatives: ['Fill blanks with the mean'],
    },
    {
      id: 'city-encoding',
      column: 'city',
      chosen: 'Make one yes-or-no column for each of the 7 cities',
      value: 'Columns for Pune, Surat, Delhi, Mumbai, Jaipur, Nagpur, Indore.',
      reason: 'There are 10 values or fewer, and they have no order. Spellings such as “pune” and “SURAT” were fixed first.',
      decided_by: 'rule',
      alternatives: ['Use how often each city appears'],
    },
    {
      id: 'date-parts',
      column: 'application_date',
      chosen: 'Split into year, month and weekday',
      reason: 'Models can’t learn from a full date, but they can learn from its parts.',
      decided_by: 'rule',
      alternatives: ['Leave this column out'],
    },
    {
      id: 'id-drop',
      column: 'loan_id',
      chosen: 'Leave this column out',
      reason: 'Every value is different, so it is an ID and holds no pattern. You approved this.',
      decided_by: 'user',
      alternatives: [],
    },
  ]),
  warnings: [
    'The first two models are very close. The gap between them is smaller than their normal spread, so either is a fair choice.',
    'Only 22% of the loans were not repaid. More examples of unpaid loans would make the scores more certain.',
  ],
  errors: ['It misses 9 of the 52 unpaid loans in the test set. Most of them have a blank income.'],
}

export const houseResults: Results = {
  file_name: 'houses.csv',
  task: 'regression',
  rows: { before: 1460, after: 1460 },
  columns: { before: 14, after: 31 },
  blanks: { before: 268, after: 0 },
  train_rows: 1168,
  test_rows: 292,
  ranking: {
    metric: 'mae',
    baseline: 55800,
    beats_baseline: true,
    test_score: 18240,
    test_baseline: 57100,
    models: [
      { name: 'Gradient boosting', score: 17650, spread: 1120, fit_seconds: 1.6 },
      { name: 'Extra trees', score: 18410, spread: 1290, fit_seconds: 2.2 },
      { name: 'Random forest', score: 18930, spread: 1240, fit_seconds: 2.9 },
      { name: 'Linear model', score: 21380, spread: 1610, fit_seconds: 0.2 },
      { name: 'Nearest neighbours', score: 26040, spread: 1480, fit_seconds: 0.1 },
    ],
  },
  files: files('1,168', '292', 'tree'),
  best_kind: 'tree',
  decisions: decisions([
    {
      id: 'price-log',
      column: 'lot_area',
      chosen: 'Shorten the long tail with a logarithm',
      reason: 'Most plots are small and a few are very large.',
      decided_by: 'default',
      alternatives: ['Leave it as it is', 'Pull the extremes back to a limit'],
    },
    {
      id: 'quality-order',
      column: 'quality',
      chosen: 'Use numbers in an order, from poor to excellent',
      reason: 'You approved this order in the plan.',
      decided_by: 'user',
      alternatives: [],
    },
    {
      id: 'garage-blanks',
      column: 'garage_type',
      chosen: 'Make blanks their own group',
      reason: 'A blank here most likely means that the house has no garage.',
      decided_by: 'llm',
      confidence: 0.94,
      alternatives: ['Fill blanks with the most common value'],
    },
  ]),
  warnings: ['The first three models are close. The gap between them is smaller than their normal spread.'],
  errors: ['It is furthest off for the most expensive tenth of the houses, where it usually guesses too low.'],
}

export const customerResults: Results = {
  file_name: 'customers.csv',
  task: 'clustering',
  rows: { before: 2000, after: 2000 },
  columns: { before: 8, after: 12 },
  blanks: { before: 61, after: 0 },
  train_rows: 1600,
  test_rows: 400,
  ranking: {
    metric: 'silhouette',
    baseline: 0.12,
    beats_baseline: true,
    test_score: 0.4,
    test_baseline: 0.12,
    models: [
      { name: 'K-means', score: 0.41, spread: 0.01, fit_seconds: 0.1 },
      { name: 'Gaussian mixture', score: 0.38, spread: 0.02, fit_seconds: 0.2 },
      { name: 'Bisecting k-means', score: 0.36, spread: 0.02, fit_seconds: 0.1 },
      { name: 'Birch', score: 0.33, spread: 0.03, fit_seconds: 0.1 },
    ],
  },
  group_sizes: [140, 120, 84, 56],
  files: files('1,600', '400', 'linear'),
  best_kind: 'linear',
  decisions: decisions([
    {
      id: 'spend-scale',
      column: 'yearly_spend',
      chosen: 'Use a scale that ignores extremes',
      reason: 'A few customers spend far more than the rest.',
      decided_by: 'rule',
      alternatives: ['Use average 0 and spread 1', 'Squeeze between 0 and 1'],
    },
    {
      id: 'customer-id',
      column: 'customer_id',
      chosen: 'Leave this column out',
      reason: 'Every value is different, so it is an ID and holds no pattern. You approved this.',
      decided_by: 'user',
      alternatives: [],
    },
  ]),
  warnings: ['Groups are a way to look at your data, not a proven fact. Check that they make sense to you before you use them.'],
  errors: [],
}
