import type { ReactNode } from 'react'
import { exampleBaseline, exampleRanking, otherDeliverables } from '../../data/landingContent'

type TileProps = { title: string; body: string; wide?: boolean; children?: ReactNode }

function Tile({ title, body, wide, children }: TileProps) {
  return (
    <div className={`panel flex flex-col p-6 lg:p-7 ${wide ? 'sm:col-span-2' : ''}`}>
      <h3 className="text-title">{title}</h3>
      <p className="mt-1 text-body text-muted">{body}</p>
      {children}
    </div>
  )
}

function SplitFiles() {
  return (
    <div className="mt-7 grid flex-1 auto-rows-fr gap-1.5 text-sm">
      {['For linear models', 'For tree models'].map((label) => (
        <div key={label} className="grid grid-cols-[3fr_1fr] gap-1.5">
          <div className="flex min-h-18 flex-col justify-end rounded-[7px] bg-raised px-4 py-3">
            train.csv
            <span className="text-muted">{label}</span>
          </div>
          <div className="flex flex-col justify-end rounded-[7px] border border-line px-3 py-3 text-muted">
            test.csv
          </div>
        </div>
      ))}
    </div>
  )
}

function ModelRanking() {
  return (
    <div className="mt-6 text-sm">
      {[...exampleRanking, exampleBaseline].map(({ model, score }, index) => {
        const isBaseline = model === exampleBaseline.model
        const bar =
          index === 0
            ? 'bg-linear-to-r from-[#8e939c] to-white shadow-[0_0_14px_rgb(232_237_247/0.5)]'
            : 'bg-[#5c5f65]'
        return (
          <div
            key={model}
            className={`grid grid-cols-[9.5em_1fr_2.6em] items-center gap-3 py-1.5 lg:grid-cols-[11em_1fr_3em] ${
              isBaseline ? 'text-muted' : ''
            }`}
          >
            <span>{model}</span>
            <span className={`h-1.5 rounded-full ${bar}`} style={{ width: `${score * 100}%` }} />
            <span className="text-right">{score.toFixed(2)}</span>
          </div>
        )
      })}
    </div>
  )
}

export function Deliverables() {
  return (
    <section className="page pt-24 lg:pt-36">
      <h2 className="text-headline">What you receive</h2>
      <div className="mt-10 grid gap-3.5 sm:grid-cols-2 lg:mt-14 lg:grid-cols-4">
        <Tile wide title="Train and test files" body="Clean, split and ready for the kind of model you plan to use.">
          <SplitFiles />
        </Tile>
        <Tile wide title="Your five best models" body="Ranked for your data and compared with a simple guess. Example scores.">
          <ModelRanking />
        </Tile>
        {otherDeliverables.map((item) => (
          <Tile key={item.title} {...item} />
        ))}
      </div>
    </section>
  )
}
