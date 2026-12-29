import { ButtonLink } from '../ui/ButtonLink'

export function FinalCta() {
  return (
    <section className="page py-28 lg:py-42">
      <h2 className="metal-text text-[clamp(2.5rem,5.6vw,4.7rem)]">Bring your messiest CSV.</h2>
      <div className="mt-8 flex flex-wrap items-center gap-x-6 gap-y-4">
        <ButtonLink to="/signup">Let's start</ButtonLink>
        <span className="text-muted">Up to 2 lakh rows</span>
      </div>
    </section>
  )
}
