import { useEffect } from 'react'

/** Names the browser tab. Without a title, it shows the site's own. */
export function usePageTitle(title?: string) {
  useEffect(() => {
    document.title = title ? `${title} | Evindra` : 'Evindra: train and test sets you can trust'
  }, [title])
}
