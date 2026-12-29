import { columns, rows, STAGE, stages, viewCell, type CellView, type Stage } from '../../data/sampleDataset'

const grid = 'grid grid-cols-[1.1fr_.8fr_1.1fr_1.1fr_1fr_.9fr] px-1.5 lg:px-3'
const cell =
  'my-px whitespace-nowrap rounded-md px-[5px] py-[3px] transition-colors duration-300 lg:my-0.5 lg:px-2 lg:py-[7px] short:py-[3px]'

const tones: Record<CellView['tone'], string> = {
  plain: '',
  problem: 'bg-problem/20 text-problem',
  fixed: 'bg-fixed/12 text-fixed',
}

/** The sample file, its current state, and the log of what was found or decided. */
export function DatasetPanel({ stage }: { stage: Stage }) {
  const { status, log } = stages[stage]
  const isSplit = stage >= STAGE.split
  const idDropped = stage >= STAGE.ready ? 'line-through opacity-40' : ''

  return (
    <div className="panel panel-lit relative overflow-hidden text-xs leading-[1.4] lg:text-[0.9375rem]">
      <span key={`glint-${stage}`} className="glint" />

      <div className="flex justify-between gap-4 border-b border-line px-3.5 py-2.5 lg:px-5 lg:py-3.5">
        <span>loans.csv</span>
        <span className={stage === STAGE.check ? 'text-problem' : 'text-muted'}>{status}</span>
      </div>

      <div role="table" aria-label="Sample loan data being prepared" className="relative overflow-hidden py-1.5">
        {stage === STAGE.check && <span className="scan" />}

        <div role="row" className={`${grid} text-muted`}>
          {columns.map((name, i) => (
            <span role="columnheader" key={name} className={`${cell} ${i === 0 ? idDropped : ''}`}>
              {name}
            </span>
          ))}
          <span role="columnheader" className={cell}>
            <span className="sr-only">Set</span>
          </span>
        </div>

        {rows.map((row, index) => {
          const removed = row.duplicate && stage >= STAGE.clean
          const inTest = row.set === 'Test' && isSplit
          return (
            <div
              role="row"
              key={index}
              aria-hidden={removed || undefined}
              className={`grid transition-[grid-template-rows,opacity,background-color] duration-500 ease-soft ${
                removed ? 'grid-rows-[0fr] opacity-0' : 'grid-rows-[1fr]'
              } ${inTest ? 'bg-raised text-muted' : ''}`}
            >
              <div className={`${grid} min-h-0 overflow-hidden`}>
                {columns.map((name, i) => {
                  const { value, tone } = viewCell(row, i, stage)
                  return (
                    <span
                      role="cell"
                      key={name}
                      style={{ transitionDelay: stage === STAGE.check ? `${150 + index * 90}ms` : '0ms' }}
                      className={`${cell} ${tones[tone]} ${i === 0 ? idDropped : ''}`}
                    >
                      {value || '–'}
                    </span>
                  )
                })}
                <span role="cell" className={`${cell} text-muted`}>
                  {isSplit && row.set}
                </span>
              </div>
            </div>
          )
        })}
      </div>

      <div className="min-h-[104px] border-t border-line px-3.5 py-2 lg:min-h-[152px] lg:px-5 lg:py-3 short:min-h-[128px] short:py-2">
        {log.length === 0 && <p className="py-1 text-muted">Checking the file…</p>}
        {log.map(({ subject, detail, by }, index) => (
          <div
            key={`${stage}-${subject}`}
            style={{ animationDelay: `${index * 90}ms` }}
            className="rise grid grid-cols-[5.2em_1fr_auto] gap-2 py-[3px] lg:grid-cols-[6.2em_1fr_auto] lg:gap-3.5 lg:py-[5px] short:py-[3px]"
          >
            <span>{subject}</span>
            <span className="text-muted">{detail}</span>
            <span className={by.startsWith('AI') ? 'text-problem' : 'text-muted'}>{by}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
