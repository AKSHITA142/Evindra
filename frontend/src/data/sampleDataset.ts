/** The small loan dataset that the landing page cleans as the visitor scrolls. */

export const STAGE = { raw: 0, check: 1, clean: 2, split: 3, ready: 4 } as const
export type Stage = (typeof STAGE)[keyof typeof STAGE]

export type SampleRow = {
  cells: string[]
  set: 'Train' | 'Test'
  duplicate?: boolean
  /** Column indexes that have a problem in the raw file. */
  problems?: number[]
  /** Values after cleaning, by column index. An empty string is a blank. */
  cleaned?: Record<number, string>
  /** Values learned from the training rows, by column index. */
  filled?: Record<number, string>
}

export const columns = ['loan_id', 'age', 'income', 'city', 'repaid']

export const rows: SampleRow[] = [
  { cells: ['L-101', '34', '52,000', 'Pune', 'Yes'], set: 'Train' },
  {
    cells: ['L-102', '', '48,500', 'pune', 'No'],
    set: 'Train',
    problems: [1, 3],
    cleaned: { 3: 'Pune' },
    filled: { 1: '36' },
  },
  { cells: ['L-103', '41', '61,200', 'Surat', 'Yes'], set: 'Train' },
  {
    cells: ['L-103', '41', '61,200', 'Surat', 'Yes'],
    set: 'Train',
    duplicate: true,
    problems: [0, 1, 2, 3, 4],
  },
  {
    cells: ['L-104', '290', '39,000', 'Surat', 'No'],
    set: 'Train',
    problems: [1],
    cleaned: { 1: '' },
    filled: { 1: '36' },
  },
  {
    cells: ['L-105', '29', '', 'Jaipur', 'Yes'],
    set: 'Train',
    problems: [2],
    filled: { 2: '48,500' },
  },
  {
    cells: ['L-107', '38', '44,100', 'SURAT', 'No'],
    set: 'Train',
    problems: [3],
    cleaned: { 3: 'Surat' },
  },
  { cells: ['L-106', '52', '75,400', 'Pune', 'Yes'], set: 'Test' },
  { cells: ['L-108', '47', '58,300', 'Jaipur', 'No'], set: 'Test' },
]

export type LogEntry = { subject: string; detail: string; by: string }

export const stages: Record<Stage, { status: string; log: LogEntry[] }> = {
  [STAGE.raw]: { status: 'As uploaded, 9 rows', log: [] },
  [STAGE.check]: {
    status: '6 problems found',
    log: [
      { subject: 'Missing', detail: 'Blanks in age and income', by: '2' },
      { subject: 'Repeated', detail: 'L-103 appears twice', by: '1' },
      { subject: 'Impossible', detail: 'An age of 290', by: '1' },
      { subject: 'Spelling', detail: 'pune and SURAT', by: '2' },
    ],
  },
  [STAGE.clean]: {
    status: 'Cleaned, 8 rows',
    log: [
      { subject: 'L-103', detail: 'Removed the repeated row', by: 'Rule' },
      { subject: 'age', detail: '290 is impossible, now blank', by: 'Rule' },
      { subject: 'city', detail: 'One spelling for each city', by: 'Rule' },
    ],
  },
  [STAGE.split]: {
    status: '6 train, 2 test',
    log: [
      { subject: 'split', detail: 'Same mix of outcomes in both', by: 'You' },
      { subject: 'test', detail: 'Locked until the final score', by: 'Rule' },
    ],
  },
  [STAGE.ready]: {
    status: 'Ready to use',
    log: [
      { subject: 'age', detail: 'Filled with the train median, 36', by: 'Rule' },
      { subject: 'income', detail: 'Filled with the median, 48,500', by: 'AI, review' },
      { subject: 'loan_id', detail: 'Dropped, it only names a row', by: 'You' },
    ],
  },
}

export type CellView = { value: string; tone: 'plain' | 'problem' | 'fixed' }

/** What a cell shows, and how it is marked, at a given stage. */
export function viewCell(row: SampleRow, column: number, stage: Stage): CellView {
  const cleaned = row.cleaned?.[column]
  const filled = row.filled?.[column]

  if (stage >= STAGE.ready && filled !== undefined) return { value: filled, tone: 'fixed' }
  if (stage >= STAGE.clean && cleaned !== undefined) {
    return { value: cleaned, tone: stage === STAGE.clean ? 'fixed' : 'plain' }
  }
  const marked = stage === STAGE.check && row.problems?.includes(column)
  return { value: row.cells[column], tone: marked ? 'problem' : 'plain' }
}
