import { STAGE, type Stage } from './sampleDataset'

export const storySteps: { stage: Stage; title: string; body: string }[] = [
  {
    stage: STAGE.check,
    title: 'First, it finds the problems.',
    body: 'Missing values, repeated rows, an age of 290, cities spelled two ways. Evindra marks them all before it changes anything.',
  },
  {
    stage: STAGE.clean,
    title: 'Then it fixes what is plainly wrong.',
    body: 'Repeated rows go. Impossible values become blanks. Spellings are made to match. Nothing is guessed.',
  },
  {
    stage: STAGE.split,
    title: 'It locks the test set away.',
    body: 'Some rows are kept aside for a fair final exam. Nothing Evindra learns from here on can come from them.',
  },
  {
    stage: STAGE.ready,
    title: 'It fills every gap for a reason.',
    body: "You see what was chosen, why, and who chose it. Don't agree? Change it and run it again.",
  },
]

export const decisionMakers = [
  {
    title: 'Rules go first',
    body: 'Fixed rules handle every clear case, the same way each time.',
  },
  {
    title: 'AI handles the unclear cases',
    body: 'When the rules can’t settle it, AI picks from a short approved list and marks the choice for your review. It sees column names and statistics, never your rows.',
  },
  {
    title: 'You have the last word',
    body: 'What to predict, how to split and which columns to drop all wait for your approval.',
  },
]

/** Example scores only. They illustrate the ranking a user receives. */
export const exampleRanking = [
  { model: 'Gradient boosting', score: 0.87 },
  { model: 'Random forest', score: 0.85 },
  { model: 'Extra trees', score: 0.84 },
  { model: 'XGBoost', score: 0.83 },
  { model: 'Logistic regression', score: 0.79 },
]
export const exampleBaseline = { model: 'Simple guess', score: 0.5 }

export const otherDeliverables = [
  { title: 'The trained model', body: 'The best model, ready to use in Python.' },
  { title: 'The pipeline', body: 'Repeat the exact same steps on new data.' },
  { title: 'The schema', body: 'Every column, its type and its order.' },
  { title: 'The report', body: 'Each decision, its reason, and who made it.' },
]
