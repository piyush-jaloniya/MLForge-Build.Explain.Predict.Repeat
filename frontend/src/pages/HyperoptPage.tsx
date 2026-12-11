import { useCallback, useState, useEffect, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { useSessionStore, useUIStore } from '../store'
import { evaluationHelp, explain, help, modelHelp, preprocessHelp, splitColumnOptions, splitOptions, uploadHelp } from '../lib/optionHelp'
import { cn } from '../lib/utils'
import DropdownSelect from '../components/DropdownSelect'
import PlotlyChart from '../components/PlotlyChart'
import api, { getAvailableModels, startTraining } from '../api/client'

const MODELS = [
  'random_forest', 'gradient_boosting', 'xgboost', 'lightgbm',
  'logistic_regression', 'ridge', 'svm', 'decision_tree', 'knn',
]

type Job = {
  job_id: string
  model_name: string
  status: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
  trials_done: number
  n_trials: number
  current_best: number | null
  progress_pct?: number
  error?: string | null
}

type TuningResult = {
  job_id: string
  model_name: string
  best_score: number
  best_params: Record<string, unknown>
  metric: string
  n_trials: number
}

const inProgress = (job: Job) => job.status === 'queued' || job.status === 'running'

export default function HyperoptPage() {
  const navigate = useNavigate()
  const session = useSessionStore((s) => s.session)
  const notify = useUIStore((s) => s.notify)
  const [modelName, setModelName] = useState('random_forest')
  const [nTrials, setNTrials] = useState(30)
  const [timeoutSecs, setTimeoutSecs] = useState(120)
  const [splitStrategy, setSplitStrategy] = useState('random')
  const [splitColumn, setSplitColumn] = useState('')
  const [jobs, setJobs] = useState<Job[]>([])
  const [activeId, setActiveId] = useState('')
  const [results, setResults] = useState<Record<string, { data: TuningResult; chart: Record<string, unknown> }>>({})
  const [models, setModels] = useState<string[]>([])
  const [training, setTraining] = useState(false)
  const [loading, setLoading] = useState(false)
  const activeJob = jobs.find(job => job.job_id === activeId) ?? jobs[0]
  const result = activeJob ? results[activeJob.job_id]?.data : null
  const historyChart = activeJob ? results[activeJob.job_id]?.chart : null
  const pollRef = useRef<Record<string, ReturnType<typeof setInterval>>>({})

  const pollJob = useCallback((id: string) => {
    if (pollRef.current[id]) return
    const stop = () => {
      clearInterval(pollRef.current[id])
      delete pollRef.current[id]
    }
    pollRef.current[id] = setInterval(async () => {
      try {
        const { data } = await api.get<Job>(`/api/hyperopt/status/${id}`)
        setJobs(current => current.map(job => job.job_id === id ? data : job))
        if (!inProgress(data)) {
          stop()
          if (data.status === 'complete') notify('success', 'Tuning complete')
          if (data.status === 'failed') notify('error', data.error || 'Tuning failed')
        }
      } catch {
        stop()
        notify('error', 'Could not refresh tuning. Reopen Hyperparameter Tuning to reconnect.')
      }
    }, 1500)
  }, [notify])

  useEffect(() => {
    if (!session?.session_id) return
    let mounted = true
    api.get<{ jobs: Job[] }>('/api/hyperopt/jobs', { params: { session_id: session.session_id } })
      .then(({ data }) => {
        if (!mounted) return
        setJobs(current => [...current, ...data.jobs.filter(job => !current.some(row => row.job_id === job.job_id))])
        data.jobs.filter(inProgress).forEach(job => pollJob(job.job_id))
      }).catch(() => notify('error', 'Could not restore tuning jobs'))
    return () => {
      mounted = false
      Object.values(pollRef.current).forEach(clearInterval)
      pollRef.current = {}
      setJobs([])
      setActiveId('')
    }
  }, [session?.session_id, notify, pollJob])

  useEffect(() => {
    if (!activeJob || activeJob.status !== 'complete' || result) return
    const id = activeJob.job_id
    let mounted = true
    Promise.all([
      api.get<TuningResult>(`/api/hyperopt/results/${id}`),
      api.get<{ chart: Record<string, unknown> }>(`/api/viz/hyperopt-history/${id}`),
    ]).then(([resultResponse, historyResponse]) => {
      if (mounted) setResults(current => ({
        ...current, [id]: { data: resultResponse.data, chart: historyResponse.data.chart },
      }))
    }).catch(() => {
      if (mounted) notify('error', 'Could not load the tuning results')
    })
    return () => { mounted = false }
  }, [activeJob, result, notify])

  useEffect(() => {
    if (!session?.task_type) return
    let mounted = true
    getAvailableModels(session.task_type).then(response => {
      if (!mounted) return
      const available = response.data.models.map((item: { name: string }) => item.name)
      setModels(MODELS.filter(model => available.includes(model)))
    }).catch(() => notify('error', 'Could not load tunable models'))
    return () => { mounted = false }
  }, [session?.task_type, notify])

  if (!session) return <div className="hyperopt-shell text-center">No session. <a {...help(uploadHelp)} href="/">Upload</a></div>
  if (!session.target_col) return <div className="hyperopt-shell text-center">No feature selection. <a {...help(preprocessHelp)} href="/preprocess">Preprocess</a></div>

  const startJob = async () => {
    setLoading(true)
    try {
      const { data } = await api.post<{ job_id: string }>('/api/hyperopt/start', {
        session_id: session.session_id, model_name: modelName, n_trials: nTrials, timeout_seconds: timeoutSecs,
        feature_cols: session.feature_cols, target_col: session.target_col, task_type: session.task_type,
        split_strategy: splitStrategy, split_column: splitStrategy === 'random' ? undefined : splitColumn,
      })
      const job: Job = {
        job_id: data.job_id, model_name: modelName, status: 'queued',
        trials_done: 0, n_trials: nTrials, current_best: null,
      }
      setJobs(current => [job, ...current.filter(entry => entry.job_id !== job.job_id)])
      setActiveId(job.job_id)
      pollJob(job.job_id)
      notify('info', 'Tuning started')
    } catch (error: any) {
      notify('error', error?.response?.data?.detail || 'Failed to start tuning')
    } finally {
      setLoading(false)
    }
  }

  const statusClass = (s: string) => ({
    complete: 'text-emerald-600',
    running: 'text-brand-600',
    queued: 'text-amber-600',
    failed: 'text-red-600',
  })[s] || 'text-slate-500'

  return (
    <div className="hyperopt-shell">
      <h1 className="hyperopt-title">Hyperparameter Tuning</h1>
      <p className="hyperopt-subtitle">Optuna TPE search — {session.feature_cols.length} features → {session.target_col} ({session.task_type})</p>

      <div className="hyperopt-grid">
        <div className="hyperopt-sidebar">
          <h3 className="hyperopt-sidebar-title">Configure Search</h3>
          <div className="hyperopt-field">
            <label className="hyperopt-label">Model</label>
            <DropdownSelect
              value={modelName}
              onChange={setModelName}
              ariaLabel="Model"
              description="Choose the algorithm whose settings you want to tune."
              options={models.map(m => ({ value: m, label: m.replace(/_/g, ' '), description: modelHelp(m) }))}
              buttonClassName="w-full"
            />
          </div>
          <div className="hyperopt-field">
            <label className="hyperopt-label">Trials: {nTrials}</label>
            <input type="range" min={10} max={100} step={5} value={nTrials}
              onChange={e => setNTrials(+e.target.value)} className="hyperopt-range" aria-label="Trial count" {...help("Set the maximum number of parameter combinations to try.")} />
            <div className="hyperopt-range-meta">
              <span>10</span><span>100</span>
            </div>
          </div>
          <div className="hyperopt-field">
            <label className="hyperopt-label">Timeout: {timeoutSecs}s</label>
            <input type="range" min={30} max={600} step={30} value={timeoutSecs}
              onChange={e => setTimeoutSecs(+e.target.value)} className="hyperopt-range" aria-label="Timeout seconds" {...help("Set the time limit for starting new tuning trials, in seconds.")} />
          </div>
          <div className="hyperopt-field grid gap-1 text-sm">
            <label htmlFor="tuning-split">Evaluation split</label>
            <DropdownSelect id="tuning-split" value={splitStrategy} onChange={setSplitStrategy}
              ariaLabel="Evaluation split" description={evaluationHelp} options={splitOptions} />
          </div>
          {splitStrategy !== 'random' && (
            <DropdownSelect value={splitColumn} onChange={setSplitColumn} ariaLabel="Split column"
              className="mb-3" placeholder="Select a split column"
              description={splitStrategy === 'time' ? 'Choose the column that orders rows by time.' : 'Choose the column that identifies related rows.'}
              disabledDescription="Leave a column out of the model inputs in Preprocess to use it for the split."
              options={splitColumnOptions(session.raw_column_names ?? session.column_names, session.feature_cols, session.target_col, splitStrategy)} />
          )}
          <button {...help(loading ? "The search is starting." : !models.includes(modelName) ? "Choose a model that supports tuning first." : splitStrategy !== 'random' && !splitColumn ? "Choose a split column first." : "Try model settings using cross-validation on the training data.")} onClick={startJob} aria-disabled={loading || !models.includes(modelName) || (splitStrategy !== 'random' && !splitColumn)} className="hyperopt-start-btn">
            {loading ? 'Starting…' : 'Start Search'}
          </button>

          {jobs.length > 0 && (
            <div className="hyperopt-jobs-wrap">
              <h4 className="hyperopt-jobs-title">Jobs</h4>
              {jobs.map(j => (
                <button type="button" key={j.job_id} {...help(`Show progress and results for ${j.model_name.replace(/_/g, " ")} job ${j.job_id.slice(0, 8)}.`)} onClick={() => setActiveId(j.job_id)} className={cn('hyperopt-job w-full text-left', activeJob?.job_id === j.job_id && 'hyperopt-job--active')}>
                  <div className="hyperopt-job-title">{j.model_name}</div>
                  <div className="hyperopt-job-meta">
                    <span className={statusClass(j.status)}>{j.status}</span>
                    <span>{j.trials_done}/{j.n_trials}</span>
                  </div>
                  {j.status === 'running' && (
                    <progress className="hyperopt-progress" value={j.progress_pct || 0} max={100} />
                  )}
                </button>
              ))}
            </div>
          )}
        </div>

        <div>
          {activeJob && (
            <div className="hyperopt-main-card">
              <h3 className="hyperopt-main-title">
                {activeJob.model_name} — <span className={statusClass(activeJob.status)}>{activeJob.status}</span>
              </h3>
              <div className="hyperopt-stats">
                {[
                  { label: 'Trials Done', description: "The number of trials finished out of the limit set for the search.", value: `${activeJob.trials_done} / ${activeJob.n_trials}` },
                  { label: 'Progress', description: "How far the search has progressed.", value: `${activeJob.progress_pct ?? 0}%` },
                  { label: 'Best Score', description: "The best training cross-validation score found so far.", value: activeJob.current_best != null ? activeJob.current_best.toFixed(4) : '—' },
                ].map(({ label, value, description }) => (
                  <div key={label} {...explain(description)} className="hyperopt-stat">
                    <div className="hyperopt-stat-value">{value}</div>
                    <div className="hyperopt-stat-label">{label}</div>
                  </div>
                ))}
              </div>
              {(activeJob.status === 'queued' || activeJob.status === 'running') && (
                <>
                  <progress className="hyperopt-progress-lg w-full" value={activeJob.progress_pct ?? 0} max={100} />
                  <button {...help("Request cancellation of this queued or running tuning job.")} className="mt-2 text-sm underline" onClick={async () => {
                    try {
                      const response = await api.post<Job>(`/api/hyperopt/cancel/${activeJob.job_id}`)
                      setJobs(current => current.map(job => job.job_id === activeJob.job_id ? { ...job, ...response.data } : job))
                    } catch {
                      notify('error', 'Could not cancel this tuning job')
                    }
                  }}>Cancel tuning</button>
                </>
              )}
            </div>
          )}

          {result && (
            <div className="hyperopt-result-grid">
              <div className="hyperopt-result-panel">
                <h3 className="hyperopt-result-title">Best Hyperparameters</h3>
                <div className="hyperopt-score">
                  <span {...explain("The best mean cross-validation score on the training rows.")} className="hyperopt-score-value">
                    Best {result.metric}: {result.best_score.toFixed(4)}
                  </span>
                  <div className="hyperopt-score-note">{result.n_trials} trials completed</div>
                </div>
                <div className="hyperopt-params">
                  {Object.entries(result.best_params || {}).map(([k, v]) => (
                    <div key={k} className="hyperopt-param-row">
                      <span className="hyperopt-param-key">{k}</span>
                      <span className="hyperopt-param-value">{String(v)}</span>
                    </div>
                  ))}
                  {Object.keys(result.best_params || {}).length === 0 && (
                    <p className="hyperopt-none">No tunable parameters for this model.</p>
                  )}
                </div>
              </div>

              <div className="hyperopt-train-panel">
                <div className="hyperopt-train-emoji">Ready</div>
                <div className="hyperopt-train-text">Ready to train with best params!</div>
                <div className="hyperopt-train-note">Go to Train and use these hyperparameters to get the optimised model.</div>
                <button {...help(training ? "The training job is starting." : "Start a new training run with the best settings found by this search.")} className="hyperopt-train-link" aria-disabled={training} onClick={async () => {
                  setTraining(true)
                  try {
                    await startTraining({ session_id: session.session_id, model_name: result.model_name, tuning_job_id: result.job_id })
                    navigate('/train')
                  } catch (error: any) {
                    notify('error', error?.response?.data?.detail || 'Failed to start training')
                  } finally {
                    setTraining(false)
                  }
                }}>Train with these parameters</button>
              </div>
            </div>
          )}

          {historyChart && (
            <div className="hyperopt-history-card">
              <h3 {...explain('Track the cross-validation score for each trial and the best score found so far.')} className="hyperopt-history-title">Optimization History</h3>
              <PlotlyChart figure={historyChart} height={350} />
            </div>
          )}

          {!activeJob && (
            <div className="hyperopt-empty-state">
              <div className="hyperopt-empty-state-emoji">Search</div>
              <div>Configure and start a hyperparameter search to find the best settings for your model.</div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
