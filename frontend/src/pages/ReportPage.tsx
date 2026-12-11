import { lazy, Suspense, useState } from 'react'
import { isAxiosError } from 'axios'
import { Download, FileText, GitBranch, Loader2, Wand2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useModelStore, useSessionStore, useUIStore } from '../store'
import api from '../api/client'
import { chooseRunHelp, help, runOption, trainingHelp, uploadHelp } from '../lib/optionHelp'
import DropdownSelect from '../components/DropdownSelect'

const ReportMarkdown = lazy(() => import('../components/ReportMarkdown'))

interface ReportResponse {
  run_id: string
  report: string
  ai_prioritized: boolean
  ai_error: string | null
}

export default function ReportPage() {
  const runs = useModelStore(s => s.runs)
  const activeRunId = useModelStore(s => s.activeRunId)
  const session = useSessionStore(s => s.session)
  const notify = useUIStore(s => s.notify)
  const [selectedRunId, setSelectedRunId] = useState('')
  const [response, setResponse] = useState<ReportResponse | null>(null)
  const [loading, setLoading] = useState(false)

  const completedRuns = runs.filter(run => run.status === 'complete')
  const runId = completedRuns.find(run => run.run_id === selectedRunId)?.run_id
    ?? completedRuns.find(run => run.run_id === activeRunId)?.run_id
    ?? completedRuns[0]?.run_id ?? ''
  const report = response?.run_id === runId ? response : null

  const generateReport = async () => {
    if (!session || !runId) return
    setLoading(true)
    try {
      const result = await api.get<ReportResponse>(`/api/ai/report/${runId}`, {
        params: { session_id: session.session_id },
      })
      setResponse(result.data)
      notify('success', 'Report generated')
    } catch (error) {
      const detail = isAxiosError<{ detail?: string }>(error) ? error.response?.data?.detail : null
      notify('error', detail ?? 'Could not generate the experiment report')
    } finally {
      setLoading(false)
    }
  }

  const downloadReport = () => {
    if (!report) return
    const blob = new Blob([report.report], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `mlforge-report-${report.run_id.slice(0, 8)}.md`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6 md:p-10">
      <header className="flex flex-col justify-between gap-6 rounded-3xl border border-border bg-surface p-6 md:flex-row md:items-end">
        <div>
          <h1 className="flex items-center gap-3 text-3xl font-bold tracking-tight text-foreground">
            <FileText className="text-brand-500" size={32} />
            Experiment Report
          </h1>
          <p className="mt-2 text-sm text-slate-500">Saved run metrics and suggested next checks.</p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <DropdownSelect
            value={runId}
            onChange={setSelectedRunId}
            ariaLabel="Select completed model run"
            description="Choose the completed training run to include in the report."
            disabledDescription={chooseRunHelp}
            icon={<GitBranch size={16} />}
            disabled={loading || !session || completedRuns.length === 0}
            options={completedRuns.map(run => runOption(run))}
          />
          <button type="button" {...help(loading ? "The report is being generated." : !session ? "Load a dataset first." : !runId ? chooseRunHelp : "Build a Markdown report from the saved run metrics and suggested next checks.")} onClick={generateReport} aria-disabled={loading || !session || !runId}
            className="flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-sm font-semibold text-white hover:bg-brand-600 aria-disabled:cursor-not-allowed aria-disabled:opacity-50">
            {loading ? <Loader2 size={16} className="animate-spin" /> : <Wand2 size={16} />}
            {loading ? 'Building report…' : 'Generate Report'}
          </button>
          {report && !loading && (
            <button type="button" {...help("Download the generated report as a Markdown file.")} onClick={downloadReport}
              className="flex items-center gap-2 rounded-xl border border-border px-4 py-2.5 text-sm font-semibold">
              <Download size={16} /> Download .md
            </button>
          )}
        </div>
      </header>

      <section aria-busy={loading} className="rounded-3xl border border-border bg-surface p-6 shadow-sm md:p-10">
        {loading ? <p role="status">Building the saved run report…</p> : report ? (
          <>
            <Suspense fallback={<p role="status">Loading the Markdown preview…</p>}>
              <ReportMarkdown markdown={report.report} />
            </Suspense>
            <p className="mt-6 border-t border-border pt-3 text-sm text-slate-500">
              {report.ai_prioritized
                ? 'Gemini prioritized the suggested checks. The results come from the saved run.'
                : `Showing standard next checks. ${report.ai_error ?? ''}`}
            </p>
          </>
        ) : session && runId ? (
          <p>This run is ready. Choose Generate Report to see its saved results and next checks.</p>
        ) : (
          <p>{session ? 'Complete a training run to generate a report.' : 'Upload a dataset to get started.'}{' '}
            <Link className="text-brand-600 underline" {...help(session ? trainingHelp : uploadHelp)} to={session ? '/train' : '/'}>{session ? 'Go to Train' : 'Go to Upload'}</Link>
          </p>
        )}
      </section>
    </div>
  )
}
