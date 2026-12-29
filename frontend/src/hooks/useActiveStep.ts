import { useEffect, useState, type RefObject } from 'react'

/**
 * Returns the index of the last `[data-step]` element inside `container` that
 * has scrolled past the reading line. On small screens the line sits lower,
 * because the table covers the top of the screen there. Pass `line` (0 to 1,
 * from the top of the screen) to use the same line everywhere.
 */
export function useActiveStep(container: RefObject<HTMLElement | null>, line?: number) {
  const [active, setActive] = useState(0)

  useEffect(() => {
    let frame = 0

    const update = () => {
      frame = 0
      const limit = window.innerHeight * (line ?? (window.innerWidth < 1024 ? 0.88 : 0.55))
      const steps = container.current?.querySelectorAll('[data-step]') ?? []
      let current = 0
      steps.forEach((step, index) => {
        if (step.getBoundingClientRect().top < limit) current = index
      })
      setActive(current)
    }
    const schedule = () => {
      frame ||= requestAnimationFrame(update)
    }

    update()
    window.addEventListener('scroll', schedule, { passive: true })
    window.addEventListener('resize', schedule)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('scroll', schedule)
      window.removeEventListener('resize', schedule)
    }
  }, [container, line])

  return active
}
