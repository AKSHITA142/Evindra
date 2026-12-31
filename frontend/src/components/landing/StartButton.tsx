import { useAuth } from '../../auth/AuthContext'
import { ButtonLink } from '../ui/ButtonLink'

/** The main button of the landing page. People with an account go straight to uploading. */
export function StartButton() {
  const { user } = useAuth()
  return user ? <ButtonLink to="/dashboard/jobs/new">Upload data</ButtonLink> : <ButtonLink to="/signup">Get started</ButtonLink>
}
