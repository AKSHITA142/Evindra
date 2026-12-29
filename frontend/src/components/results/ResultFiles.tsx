import { useState } from 'react'
import type { ModelKind, ResultFile } from '../../lib/results'
import { Choices } from '../ui/Choices'

export function ResultFiles({ files }: { files: ResultFile[] }) {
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
        {shown.map(({ name, about, url }) => (
          <li key={name} className="flex items-center justify-between gap-4 border-line py-3 not-last:border-b">
            <div>
              <p className="font-medium">{name}</p>
              <p className="text-sm text-muted">{about}</p>
            </div>
            {url && (
              <a href={url} download aria-label={`Download ${name}`} className="border-b border-muted hover:border-fg">
                Download
              </a>
            )}
          </li>
        ))}
      </ul>
      {!files.some((file) => file.url) && (
        <p className="mt-3 text-sm text-pretty text-muted">With your own data, you can download each file here.</p>
      )}
    </section>
  )
}
