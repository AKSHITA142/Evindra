import { Navbar } from '../components/layout/Navbar'
import { ButtonLink } from '../components/ui/ButtonLink'

/** A page with one message, such as an address that doesn't exist. */
export function MessagePage({ title }: { title: string }) {
  return (
    <>
      <Navbar />
      <main className="page flex min-h-[70vh] flex-col items-start justify-center gap-8">
        <h1 className="metal-text text-[clamp(2.4rem,5vw,4rem)]">{title}</h1>
        <ButtonLink to="/">Back to home</ButtonLink>
      </main>
    </>
  )
}
