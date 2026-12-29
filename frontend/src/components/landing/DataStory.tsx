import { useEffect, useRef, useState } from 'react'
import { storySteps } from '../../data/landingContent'
import { STAGE } from '../../data/sampleDataset'
import { useActiveStep } from '../../hooks/useActiveStep'
import { DatasetPanel } from './DatasetPanel'
import { Hero } from './Hero'

const CHECK_DELAY_MS = 1400

/** The hero and the scroll story share one table, which stays in view and changes as you scroll. */
export function DataStory() {
  const container = useRef<HTMLDivElement>(null)
  const active = useActiveStep(container)
  const [checked, setChecked] = useState(false)

  // The hero shows the raw file briefly, then marks its problems.
  useEffect(() => {
    const timer = setTimeout(() => setChecked(true), CHECK_DELAY_MS)
    return () => clearTimeout(timer)
  }, [])

  const heroStage = checked ? STAGE.check : STAGE.raw
  const stage = active === 0 ? heroStage : storySteps[active - 1].stage

  return (
    <div ref={container} className="page lg:grid lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] lg:gap-x-18">
      <Hero />

      <div className="sticky top-17 z-10 py-2.5 max-lg:-mx-5 max-lg:px-5 max-lg:pb-6 max-lg:fade-edges lg:col-start-2 lg:row-span-2 lg:row-start-1 lg:flex lg:h-[calc(100vh-4.25rem)] lg:flex-col lg:justify-center lg:self-start">
        <span className="table-glow" />
        <DatasetPanel stage={stage} />
      </div>

      <div className="lg:col-start-1">
        {storySteps.map(({ title, body }) => (
          <section
            data-step
            key={title}
            className="flex min-h-[64vh] flex-col justify-end pb-9 lg:min-h-[82vh] lg:justify-center lg:pb-0 lg:last:min-h-[calc(100vh-4.25rem)]"
          >
            <h2 className="metal-text text-[clamp(1.9rem,3vw,2.6rem)]">{title}</h2>
            <p className="mt-3.5 max-w-[27em] text-pretty text-muted">{body}</p>
          </section>
        ))}
      </div>
    </div>
  )
}
