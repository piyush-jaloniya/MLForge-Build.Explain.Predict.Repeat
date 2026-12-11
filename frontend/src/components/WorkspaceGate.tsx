import { useEffect, useState, type FormEvent, type ReactNode } from 'react'
import { help } from '../lib/optionHelp'
import { OptionHelpToggle } from './OptionHelp'
import api from '../api/client'

export default function WorkspaceGate({ children }: { children: ReactNode }) {
  const [state, setState] = useState<'loading' | 'ready' | 'locked' | 'offline'>('loading')
  const [accessToken, setAccessToken] = useState('')
  const [error, setError] = useState('')

  const check = async () => {
    setState('loading')
    try {
      const response = await api.get<{ authenticated: boolean }>('/api/auth/status')
      setState(response.data.authenticated ? 'ready' : 'locked')
    } catch {
      setState('offline')
    }
  }

  useEffect(() => {
    void check()
    const interceptor = api.interceptors.response.use(response => response, failure => {
      if (failure?.response?.status === 401 && failure.config?.url !== '/api/auth/login') {
        setState('locked')
      }
      return Promise.reject(failure)
    })
    return () => api.interceptors.response.eject(interceptor)
  }, [])

  const signIn = async (event: FormEvent) => {
    event.preventDefault()
    setError('')
    try {
      await api.post('/api/auth/login', { token: accessToken })
      setAccessToken('')
      setState('ready')
    } catch {
      setError('Could not sign in. Check your workspace token and try again.')
    }
  }

  if (state === 'ready') return children
  return (
    <main className="min-h-screen bg-background text-foreground grid place-items-center p-6">
      <div className="w-full max-w-sm rounded-xl border border-border bg-surface p-6">
        <div className="flex items-center justify-between gap-2">
          <h1 className="text-xl font-bold">MLForge workspace</h1>
          <OptionHelpToggle className="text-sm" />
        </div>
        {state === 'loading' && <p role="status">Connecting to MLForge…</p>}
        {state === 'offline' && (
          <>
            <p>Could not reach the MLForge server.</p>
            <button className="mt-3 underline" {...help("Try connecting to the MLForge server again.")} onClick={check}>Try again</button>
          </>
        )}
        {state === 'locked' && (
          <form className="mt-4 grid gap-3" onSubmit={signIn}>
            <label htmlFor="workspace-token">Workspace access token</label>
            <input {...help("Enter the access token configured for this workspace.")} id="workspace-token" className="rounded border border-border bg-background p-2"
              type="password" value={accessToken} autoComplete="current-password" required
              onChange={event => setAccessToken(event.target.value)} />
            {error && <p role="alert">{error}</p>}
            <button className="rounded bg-brand-500 p-2 font-semibold text-white" {...help("Use this workspace token to sign in.")} type="submit">Sign in</button>
          </form>
        )}
      </div>
    </main>
  )
}
