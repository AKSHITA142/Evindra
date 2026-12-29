import { decisionMakers } from '../../data/landingContent'

export function DecisionMakers() {
  return (
    <section className="page pt-20 lg:pt-16">
      <h2 className="metal-text text-[clamp(2.1rem,4vw,3.4rem)]">You always know who decided</h2>
      <div className="mt-10 border-t border-line lg:mt-14">
        {decisionMakers.map(({ title, body }) => (
          <div key={title} className="grid gap-2 border-b border-line py-7 lg:grid-cols-[4fr_7fr] lg:gap-8">
            <h3 className="text-2xl leading-snug font-medium tracking-[-0.025em]">{title}</h3>
            <p className="max-w-[36em] text-pretty text-muted">{body}</p>
          </div>
        ))}
      </div>
    </section>
  )
}
