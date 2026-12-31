import type { Results } from '../../lib/results'

type Row = [file: string, what: string, when: string]

/** What each file is for. The report has the same list, see file_guide in backend/pipeline/report.py. */
export function FileGuide({ results: { files, best_kind, task } }: { results: Results }) {
  const names = (final: boolean) => files.filter(({ variant }) => variant && (variant === best_kind) === final).map(({ name }) => name)
  const [train, test] = names(true)
  if (!train || !test) return null // an older result that doesn't say which pair is final

  const main: Row[] = [
    [train, 'Your data, cleaned and ready. A model learns from these rows.', 'To train a model yourself'],
    [test, 'Rows that were kept aside. The model has never learned from them.', 'To check your model once, at the end'],
    ['model.joblib', 'The best model, already trained.', 'To make predictions in Python'],
    [
      'test_predictions.csv',
      task === 'clustering' ? 'The group that the model gives each test row.' : 'The real answer next to the model’s answer, for each test row.',
      'To see how good the model is',
    ],
    ['report.html', 'Everything that was done to your data, and why.', 'To read or share the full story. It opens in your browser'],
  ]
  const others: Row[] = [
    [names(false).join(', '), 'The same rows, prepared for other types of model.', 'To try another type of model'],
    ['train.csv, test.csv', 'The same rows, cleaned but with blanks still empty.', 'To prepare the data in your own way'],
    ['pipeline.joblib', 'The saved preparation steps.', 'To prepare new data in the same way'],
    ['schema.json', 'The list of columns, in order.', 'To check that new data fits'],
    ['ranking.csv, models.json', 'The scores of the models that were compared.', 'To compare the models'],
    ['plan.json, decisions.json', 'The plan you approved, and every choice with its reason.', 'To look up a choice'],
    ['quality.json', 'The problems found in your file, such as blanks.', 'To fix your original data'],
    ['split.csv', 'Which row went into training and which into testing.', 'To repeat the same split'],
    ['history.json', 'What happened, with the time.', 'To follow the steps'],
    ['report.md', 'The same report, as plain text.', 'To paste it somewhere'],
  ]
  return (
    <section aria-labelledby="file-guide" className="min-w-0">
      <h2 id="file-guide" className="scroll-mt-24 text-section">
        What each file is for
      </h2>
      <p className="mt-2 text-pretty text-soft">You get these files when you download your results.</p>
      <Guide rows={main} />
      <details className="mt-4">
        <summary className="cursor-pointer text-muted transition-colors hover:text-fg">Show the extra files</summary>
        <p className="mt-2 text-pretty text-soft">These are for checking or repeating the work. Most people never need them.</p>
        <Guide rows={others.filter(([file]) => file)} />
      </details>
    </section>
  )
}

function Guide({ rows }: { rows: Row[] }) {
  return (
    <div className="mt-5 overflow-hidden rounded-xl border border-line bg-panel">
      <table className="w-full table-fixed text-left max-sm:block">
        <thead className="bg-raised text-sm text-soft max-sm:hidden">
          <tr>
            <th scope="col" className="w-[13rem] px-5 py-2.5 font-medium">
              File
            </th>
            <th scope="col" className="px-5 py-2.5 font-medium">
              What it gives you
            </th>
            <th scope="col" className="w-[30%] px-5 py-2.5 font-medium">
              When to use it
            </th>
          </tr>
        </thead>
        <tbody className="max-sm:block">
          {rows.map(([file, what, when]) => (
            <tr key={file} className="border-line align-top not-first:border-t max-sm:grid max-sm:gap-1 max-sm:px-5 max-sm:py-3.5 sm:first:border-t">
              <th scope="row" className="font-medium break-words sm:px-5 sm:py-3">
                {file}
              </th>
              <td className="text-pretty text-soft sm:px-5 sm:py-3">{what}</td>
              <td className="text-pretty text-muted sm:px-5 sm:py-3">{when}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
