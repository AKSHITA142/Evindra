import { useState, type ComponentProps } from 'react'
import { TextField } from '../ui/TextField'

export function PasswordField(props: Omit<ComponentProps<typeof TextField>, 'type' | 'label'>) {
  const [visible, setVisible] = useState(false)
  return (
    <div className="relative">
      <TextField {...props} label="Password" type={visible ? 'text' : 'password'} />
      <button
        type="button"
        onClick={() => setVisible(!visible)}
        aria-label={visible ? 'Hide password' : 'Show password'}
        className="absolute top-0 right-0 cursor-pointer text-[0.9375rem] text-muted transition-colors hover:text-fg"
      >
        {visible ? 'Hide' : 'Show'}
      </button>
    </div>
  )
}
