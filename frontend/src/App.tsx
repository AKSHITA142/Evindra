import { useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router'
import { AuthProvider } from './auth/AuthProvider'
import { GuestOnly, RequireUser } from './auth/guards'
import { AccountPage } from './pages/AccountPage'
import { AnswersPage } from './pages/AnswersPage'
import { DashboardPage } from './pages/DashboardPage'
import { DocsPage } from './pages/DocsPage'
import { JobLogsPage } from './pages/JobLogsPage'
import { JobPage } from './pages/JobPage'
import { LandingPage } from './pages/LandingPage'
import { LoginPage } from './pages/LoginPage'
import { MessagePage } from './pages/MessagePage'
import { SampleApprovalsPage } from './pages/SampleApprovalsPage'
import { SampleResultsPage } from './pages/SampleResultsPage'
import { SignupPage } from './pages/SignupPage'
import { UploadPage } from './pages/UploadPage'

/** Opens each new page at the top, as a normal page load would. */
function ScrollToTop() {
  const { pathname } = useLocation()
  // The braces matter: newer browsers return a promise from scrollTo, and React
  // would mistake a returned value for a clean-up function.
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' })
  }, [pathname])
  return null
}

export default function App() {
  return (
    <AuthProvider>
      <ScrollToTop />
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/docs" element={<DocsPage />} />
        <Route path="/sample-results" element={<SampleResultsPage />} />
        <Route path="/sample-approvals/:step?" element={<SampleApprovalsPage />} />
        <Route element={<GuestOnly />}>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/signup" element={<SignupPage />} />
        </Route>
        <Route element={<RequireUser />}>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/dashboard/account" element={<AccountPage />} />
          <Route path="/dashboard/jobs/new" element={<UploadPage />} />
          <Route path="/dashboard/jobs/:jobId" element={<JobPage />} />
          <Route path="/dashboard/jobs/:jobId/logs" element={<JobLogsPage />} />
          <Route path="/dashboard/jobs/:jobId/intake" element={<AnswersPage />} />
        </Route>
        <Route path="*" element={<MessagePage title="This page doesn't exist" />} />
      </Routes>
    </AuthProvider>
  )
}
