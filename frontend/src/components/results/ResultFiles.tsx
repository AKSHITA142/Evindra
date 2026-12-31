import { useState } from 'react'
import type { ModelKind, ResultFile } from '../../lib/results'
import { Choices } from '../ui/Choices'

const hints: Record<ModelKind, string> = {
  tree: 'Files for random forest, XGBoost and similar. Numbers keep their size.',
  linear: 'Files for linear models, support vector machines and neural networks. Numbers are scaled.',
}

/** Without `fileUrl` the files can't be downloaded, and the note says why. */
type Props = { files: ResultFile[]; bestKind?: ModelKind; fileUrl?: (name: string) => string; note: string }

export function ResultFiles({ files, bestKind = 'tree', fileUrl, note }: Props) {
  const [chosen, setChosen] = useState<ModelKind>()
  const kind = chosen ?? bestKind // running again can change the best model
  const shown = files.filter((file) => !file.variant || file.variant === kind)
  return (
    <section aria-label="Your files" className="panel p-6">
      <h2 className="text-title">Your files</h2>
      <p className="mt-1 text-sm text-pretty text-muted">The best model is already trained. It is in model.joblib.</p>
      <div className="mt-5">
        <Choices
          label="Training your own model? Choose its type"
          hint={hints[kind]}
          value={kind}
          onChange={setChosen}
          options={[
            { value: 'tree', label: 'Tree-based' },
            { value: 'linear', label: 'Linear' },
          ]}
        />
      </div>
      <ul className="mt-5">
        {shown.map(({ name, about }) => (
          <li key={name} className="flex items-center justify-between gap-4 border-line py-3 not-last:border-b">
            <div>
              <p className="font-medium">{name}</p>
              <p className="text-sm text-muted">{about}</p>
            </div>
            {fileUrl && (
              <a href={fileUrl(name)} download aria-label={`Download ${name}`} className="border-b border-muted hover:border-fg">
                Download
              </a>
            )}
          </li>
        ))}
      </ul>
      {fileUrl ? (
        <a href={fileUrl('evindra-results.zip')} download className="silver-button mt-4 px-5 py-2.5">
          Download everything
        </a>
      ) : (
        <p className="mt-3 text-sm text-pretty text-muted">{note}</p>
      )}
    </section>
  )
}
