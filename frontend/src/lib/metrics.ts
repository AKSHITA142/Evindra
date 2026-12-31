/** The scores the pipeline can use. The keys are the pipeline's own names. */
export const metrics = {
  f1_macro: { name: 'Macro-F1', meaning: 'It treats every class as equally important, also the rare ones.' },
  balanced_accuracy: { name: 'Balanced accuracy', meaning: 'It is the share found in each class, averaged over the classes.' },
  accuracy: { name: 'Accuracy', meaning: 'It is the share of right answers. It can mislead when one class is rare.' },
  recall: { name: 'Recall', meaning: 'It is the share of real cases that were found.' },
  precision: { name: 'Precision', meaning: 'It is the share of reported cases that are real.' },
  f2: { name: 'F2', meaning: 'It gives missed cases more weight than false alarms.' },
  f0_5: { name: 'F0.5', meaning: 'It gives false alarms more weight than missed cases.' },
  roc_auc: { name: 'ROC AUC', meaning: 'It shows how well the two classes are told apart.' },
  average_precision: { name: 'Average precision', meaning: 'It shows how well the rarer class is found.' },
  mae: { name: 'Average error', meaning: 'It is how far a prediction is off on average, in the unit of your column (MAE).' },
  rmse: { name: 'RMSE', meaning: 'It is the usual error in the unit of your column. Big mistakes count more.' },
  r2: { name: 'R²', meaning: 'It is how much of the variation the model explains. 1 is perfect.' },
  silhouette: { name: 'Silhouette', meaning: 'It shows how clearly the groups are separated. 1 is best, and near 0 they overlap.' },
  davies_bouldin: { name: 'Davies-Bouldin', meaning: 'It shows how much the groups overlap.' },
}

export type Metric = keyof typeof metrics

/** These need to know which of two answers you want to find. */
const twoAnswers: Metric[] = ['recall', 'precision', 'f2', 'f0_5', 'roc_auc', 'average_precision']
export const needsPositive = (metric: Metric) => twoAnswers.includes(metric)

export const lowerIsBetter = (metric: Metric) => ['mae', 'rmse', 'davies_bouldin'].includes(metric)

/** Errors are amounts such as 21,400. Every other score is a small number. */
export function formatScore(metric: Metric, value: number) {
  if (metric !== 'mae' && metric !== 'rmse') return value.toFixed(2)
  return value.toLocaleString('en-US', Math.abs(value) >= 100 ? { maximumFractionDigits: 0 } : { maximumSignificantDigits: 3 })
}
