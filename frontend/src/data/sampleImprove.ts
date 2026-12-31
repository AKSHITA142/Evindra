import type { Improve } from '../lib/results'

/** Made up like the rest of the loan sample. The ranges come from backend/pipeline/improve.py. */
export const loanImprove: Improve = {
  model: 'Gradient boosting',
  file: 'final_train.csv',
  settings: [
    {
      name: 'learning_rate',
      label: 'Learning rate',
      about: 'How big each learning step is. Smaller steps need more rounds.',
      best: '0.05',
      tested: true,
      next: '0.025 to 0.1'
    },
    {
      name: 'rounds',
      label: 'Rounds',
      about: 'How many small trees are built one after another.',
      best: '250',
      tested: true,
      next: '175 to 325'
    },
    {
      name: 'leaves',
      label: 'Leaves',
      about: 'How many end points one tree may have. Higher finds more detail.',
      best: '15',
      tested: true,
      next: '4 to 23'
    },
    {
      name: 'min_samples_leaf',
      label: 'Rows per leaf',
      about: 'The fewest rows behind one answer. Higher is simpler.',
      best: 'standard',
      tested: false,
      next: '5 to 100'
    },
    {
      name: 'l2',
      label: 'L2',
      about: 'How strongly the model is kept simple. Higher is simpler.',
      best: 'standard',
      tested: false,
      next: '0 to 10'
    },
    {
      name: 'class_weights',
      label: 'Class weights',
      about: 'Whether rows of a rare class count more (balanced).',
      best: 'balanced',
      tested: false,
      next: 'none'
    }
  ],
  tips: [
    'The best value of Leaves was the lowest one tried, so lower values may be better.'
  ],
}
