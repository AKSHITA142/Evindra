import { useState } from 'react'
import { Link } from 'react-router'
import { Footer } from '../components/layout/Footer'
import { Navbar } from '../components/layout/Navbar'
import { ResultsView } from '../components/results/ResultsView'
import { SampleNote } from '../components/results/SampleNote'
import { Choices } from '../components/ui/Choices'
import { customerResults, houseResults, loanResults } from '../data/sampleResults'
import { usePageTitle } from '../hooks/usePageTitle'

const samples = { classification: loanResults, regression: houseResults, clustering: customerResults }

export function SampleResultsPage() {
  usePageTitle('Sample results')
  const [task, setTask] = useState<keyof typeof samples>('classification')
  return (
    <>
      <Navbar />
      <main className="page pt-8 pb-28">
        <SampleNote>
          The data and scores are made up, to show what your results will look like. You can also{' '}
          <Link to="/sample-approvals" className="border-b border-muted transition-colors hover:border-fg">
            try the questions
          </Link>{' '}
          that come before them.
        </SampleNote>
        <div className="mb-12">
          <Choices
            label="Which goal do you want to see?"
            value={task}
            onChange={setTask}
            options={[
              { value: 'classification', label: 'Predict a category' },
              { value: 'regression', label: 'Predict a number' },
              { value: 'clustering', label: 'Find groups' },
            ]}
          />
        </div>
        <ResultsView key={task} results={samples[task]} />
      </main>
      <Footer />
    </>
  )
}
