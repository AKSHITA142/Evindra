import { useState } from 'react'
import type { ModelKind, ResultFile } from '../../lib/results'
import { Choices } from '../ui/Choices'

/** Without `fileUrl` the files can't be downloaded, and the note says why. */
type Props = { files: ResultFile[]; fileUrl?: (name: string) => string; note: string }

export function ResultFiles({ files, fileUrl, note }: Props) {
  const [kind, setKind] = useState<ModelKind>('tree')
  const shown = files.filter((file) => !file.variant || file.variant === kind)
  return (
    <section aria-label="Your files" className="panel p-6">
      <h2 className="text-title">Your files</h2>
      <div className="mt-4">
        <Choices
          label="Which model will you train?"
          value={kind}
          onChange={setKind}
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
