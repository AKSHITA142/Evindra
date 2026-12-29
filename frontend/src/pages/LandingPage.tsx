import { DataStory } from '../components/landing/DataStory'
import { DecisionMakers } from '../components/landing/DecisionMakers'
import { Deliverables } from '../components/landing/Deliverables'
import { FinalCta } from '../components/landing/FinalCta'
import { Footer } from '../components/layout/Footer'
import { Navbar } from '../components/layout/Navbar'

export function LandingPage() {
  return (
    <>
      <Navbar />
      <main className="overflow-x-clip">
        <DataStory />
        <DecisionMakers />
        <Deliverables />
        <FinalCta />
      </main>
      <Footer />
    </>
  )
}
