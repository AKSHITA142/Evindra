import type { ModelKind, ResultFile } from '../../lib/results'

/** Without `fileUrl` the files can't be downloaded, and the note says why. */
type Props = { files: ResultFile[]; bestKind?: ModelKind; bestModel: string; fileUrl?: (name: string) => string; note: string }

export function ResultFiles({ files, bestKind, bestModel, fileUrl, note }: Props) {
  // The train and test file that the best model learned from. The other pair is only for other types of model.
  const final = files.filter((file) => file.variant && file.variant === bestKind)
  const otherPair = files.filter((file) => file.variant && file.variant !== bestKind)
  const rest = files.filter((file) => !file.variant)
  return (
    <section aria-label="Your files" className="panel p-6">
      <h2 className="text-title">Your files</h2>
      {final.length > 0 && (
        <a href="#file-guide" className="text-sm text-muted underline underline-offset-4 transition-colors hover:text-fg">
          What is each file for?
        </a>
      )}
      {final.length > 0 && (
        <div className="mt-4 rounded-xl border border-fixed/50 px-4 pt-4 pb-1">
          <h3 className="font-medium text-fixed">Use these two files</h3>
          <p className="mt-0.5 text-sm text-pretty text-soft">
            Your final train and test files. They are made for your best model, {bestModel}.
          </p>
          <FileRows files={final} fileUrl={fileUrl} />
        </div>
      )}
      <FileRows files={rest} fileUrl={fileUrl} />
      {otherPair.length > 0 && (
        <details className="border-t border-line pt-3">
          <summary className="cursor-pointer text-muted transition-colors hover:text-fg">Files for other types of model</summary>
          <p className="mt-2 text-sm text-pretty text-muted">The same rows, prepared in another way. Most people don't need them.</p>
          <FileRows files={otherPair} fileUrl={fileUrl} />
        </details>
      )}
      {fileUrl ? (
        <a href={fileUrl('evindra-results.zip')} download className="silver-button mt-5 px-5 py-2.5">
          Download everything
        </a>
      ) : (
        <p className="mt-4 text-sm text-pretty text-muted">{note}</p>
      )}
    </section>
  )
}

function FileRows({ files, fileUrl }: Pick<Props, 'files' | 'fileUrl'>) {
  return (
    <ul className="my-2">
      {files.map(({ name, about }) => (
        <li key={name} className="flex items-center justify-between gap-4 border-line py-3 not-last:border-b">
          <div className="min-w-0">
            <p className="font-medium break-words">{name}</p>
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
  )
}
