import { useEffect, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { isAxiosError } from 'axios'
import { useModelStore, useUIStore, useSessionStore } from '../store'
import api, { exportModel, exportPowerBI, exportPowerBIEvaluation, getMetrics } from '../api/client'
import PlotlyChart from '../components/PlotlyChart'
import DropdownSelect from '../components/DropdownSelect'
import { downloadBlob } from '../lib/download'
import { chooseRunHelp, explain, help, metricHelp, runOption, trainingHelp } from '../lib/optionHelp'
import { formatMetric, primaryMetricKey } from '../lib/metricFormat'
import { cn } from '../lib/utils'
import {
  BarChart2, Download, Play, RefreshCw, Target,
  GitBranch, Activity, LayoutGrid
} from 'lucide-react'
import { Link } from 'react-router-dom'

const exportsByFormat = {
  model: {
    request: exportModel, label: 'Export .pkl', preparing: 'Preparing model…',
    helpText: 'Download the fitted model and preprocessing pipeline as a pickle file.',
    prefix: 'model', extension: 'pkl', error: 'Could not download the fitted model.',
  },
  metrics: {
    request: exportPowerBI, label: 'Power BI metrics CSV', preparing: 'Preparing CSV…',
    helpText: 'Download the evaluation metrics as a CSV for Power BI or another analysis tool.',
    prefix: 'metrics', extension: 'csv', error: 'Could not download the metrics CSV.',
  },
  evaluation: {
    request: exportPowerBIEvaluation, label: 'Power BI evaluation ZIP', preparing: 'Preparing ZIP…',
    helpText: 'Download the run summary, training fold scores, held-out predictions, and a Power BI import guide.',
    prefix: 'powerbi_evaluation', extension: 'zip', error: 'Could not download the Power BI evaluation ZIP.',
  },
} as const

type ExportFormat = keyof typeof exportsByFormat

export default function MetricsPage() {
  const activeRunId = useModelStore(s => s.activeRunId)
  const runs = useModelStore(s => s.runs)
  const metricsMap = useModelStore(s => s.metrics)
  const setActiveRun = useModelStore(s => s.setActiveRun)
  const setMetrics = useModelStore(s => s.setMetrics)
  const notify = useUIStore(s => s.notify)
  const session = useSessionStore(s => s.session)

  const [loading, setLoading] = useState(false)
  const [exporting, setExporting] = useState<ExportFormat | null>(null)
  const [chartResult, setChartResult] = useState<{
    runId: string
    confusion: Record<string, unknown> | null
    roc: Record<string, unknown> | null
    importance: Record<string, unknown> | null
  } | null>(null)

  const completedRuns = runs.filter(r => r.status === 'complete')
  const runId = completedRuns.find(run => run.run_id === activeRunId)?.run_id ?? completedRuns[0]?.run_id
  const metrics = runId ? metricsMap[runId] : null
  const currentCharts = chartResult?.runId === runId ? chartResult : null
  const cmChart = currentCharts?.confusion
  const rocChart = currentCharts?.roc
  const fiChart = currentCharts?.importance
  const sid = session?.session_id
  const primaryKey = primaryMetricKey(metrics?.task_type)
  const primaryLabel = primaryKey === 'accuracy' ? 'accuracy' : 'R²'
  const heldOut = metrics?.metrics[primaryKey]
  const trainingTime = metrics?.training_time_s ?? metrics?.metrics.training_time_s
  const folds = metrics?.cv_scores ?? []
  const mean = folds.length ? folds.reduce((sum, score) => sum + score, 0) / folds.length : null
  const deviation = mean == null ? null : Math.sqrt(folds.reduce((sum, score) => sum + (score - mean) ** 2, 0) / folds.length)

  useEffect(() => {
    if (!runId || metrics) return
    let current = true
    setLoading(true)
    getMetrics(runId)
      .then(response => { if (current) setMetrics(runId, response.data) })
      .catch(() => { if (current) notify('error', 'Failed to load metrics') })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [runId, metrics, setMetrics, notify])

  useEffect(() => {
    if (!runId || !metrics) return
    let current = true
    const loadChart = (path: string) => api.get<{ chart: Record<string, unknown> }>(`/api/viz/${path}/${runId}`, {
      params: { session_id: sid },
    }).then(response => response.data.chart).catch(() => null)
    void Promise.all([
      metrics.confusion_matrix ? loadChart('confusion-matrix') : null,
      metrics.metrics.auc_roc != null ? loadChart('roc-curve') : null,
      loadChart('feature-importance'),
    ]).then(([confusion, roc, importance]) => {
      if (current) setChartResult({ runId, confusion, roc, importance })
    })
    return () => { current = false }
  }, [runId, metrics, sid])

  const handleExport = async (format: ExportFormat) => {
    if (!runId || exporting) return
    setExporting(format)
    const option = exportsByFormat[format]
    try {
      const { data } = await option.request(runId)
      downloadBlob(data, `${option.prefix}_${runId.slice(0, 8)}.${option.extension}`)
    } catch (error) {
      if (format === 'evaluation' && isAxiosError(error) && error.response?.status === 409) {
        notify('error', 'This run has no usable saved evaluation. Retrain it to export the evaluation ZIP.')
      } else {
        notify('error', option.error)
      }
    } finally {
      setExporting(null)
    }
  }

  if (!runId) {
    return (
      <div className="min-h-full flex flex-col items-center justify-center p-6 text-center">
        <div className="w-16 h-16 bg-brand-500/10 text-brand-500 rounded-full flex items-center justify-center mb-4">
          <BarChart2 size={32} />
        </div>
        <h2 className="text-xl font-bold text-foreground">No evaluation metrics available</h2>
        <p className="text-slate-500 mb-6 mt-1 text-sm">Train at least one model to see its metrics and charts here.</p>
        <Link {...help(trainingHelp)} to="/train" className="px-6 py-2 bg-brand-500 hover:bg-brand-600 text-white rounded-xl font-medium transition-colors border border-transparent shadow-sm">
          Go to Training
        </Link>
      </div>
    )
  }

  return (
    <div className="p-6 md:p-10 max-w-7xl mx-auto space-y-6">

      {/* Header & Controls */}
      <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-6 bg-surface border border-border p-6 rounded-3xl shadow-sm">
        <div>
          <h1 className="text-3xl font-bold text-foreground tracking-tight flex items-center gap-3">
            <BarChart2 className="text-brand-500" />
            Evaluation Dashboard
          </h1>
          {metrics && (
            <p className="text-slate-500 mt-2 font-medium flex items-center gap-2 flex-wrap">
              <span className="font-bold text-foreground px-2 py-0.5 bg-surface-hover rounded-md border border-border">
                {metrics.model_name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}
              </span>
              <span className="w-1 h-1 bg-slate-400 rounded-full" />
              <span className="uppercase text-[10px] tracking-widest font-bold bg-brand-500/10 text-brand-500 px-2 py-0.5 rounded">
                {metrics.task_type}
              </span>
              <span className="w-1 h-1 bg-slate-400 rounded-full" />
              <span className="flex items-center gap-1.5 px-2 py-0.5 bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 rounded text-xs font-bold uppercase">
                <Target size={12} /> {metrics.target_col}
              </span>
              {typeof trainingTime === 'number' && (
                <span className="text-sm text-muted">Training time {trainingTime.toFixed(2)} s</span>
              )}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <DropdownSelect
            value={runId}
            onChange={setActiveRun}
            ariaLabel="Select completed model run"
            description="Choose a completed run to view its evaluation results."
            disabledDescription={chooseRunHelp}
            icon={<GitBranch size={16} />}
            placeholder="No models"
            disabled={completedRuns.length === 0}
            options={completedRuns.map(run => runOption(run))}
            buttonClassName="min-w-[200px]"
          />

          {(Object.keys(exportsByFormat) as ExportFormat[]).map(format => {
            const option = exportsByFormat[format]
            return (
              <button
                key={format}
                type="button"
                {...help(option.helpText)}
                disabled={exporting !== null}
                onClick={() => void handleExport(format)}
                className={cn(
                  "flex items-center gap-2 rounded-xl border px-4 py-2.5 text-sm font-bold disabled:opacity-50",
                  format === 'model' ? "border-emerald-400 bg-emerald-500 text-white hover:bg-emerald-600" : "border-border",
                )}
              >
                <Download size={16} /> {exporting === format ? option.preparing : option.label}
              </button>
            )
          })}

          <Link
            {...help("Open Predict with the current model run.")} to="/predict"
            className="flex items-center gap-2 px-5 py-2.5 bg-brand-500 hover:bg-brand-600 text-white rounded-xl text-sm font-bold transition-all shadow-sm active:scale-95 border border-brand-400"
          >
            <Play size={16} fill="currentColor" /> Live Predict
          </Link>
        </div>
      </div>

      <AnimatePresence mode="wait">
        {loading && !metrics ? (
          <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} className="flex flex-col items-center justify-center h-64 text-slate-400 gap-4">
            <RefreshCw size={32} className="animate-spin text-brand-500" />
            <span className="font-bold tracking-widest uppercase text-xs">Loading telemetry...</span>
          </motion.div>
        ) : metrics && (
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">

            <section aria-label="Evaluation summary" className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-2xl border border-border bg-surface p-5" {...explain(metricHelp[primaryKey])}>
                <h2 className="text-sm font-semibold text-muted">Held-out {primaryLabel}</h2>
                <p className="mt-1 text-3xl font-extrabold">{formatMetric(primaryKey, typeof heldOut === 'number' ? heldOut : null)}</p>
                <p className="mt-1 text-sm text-muted">Measured once on rows set aside from training.</p>
              </div>
              <div className="rounded-2xl border border-border bg-surface p-5" {...explain(metricHelp.cv)}>
                <h2 className="text-sm font-semibold text-muted">Mean training cross-validation {primaryLabel}</h2>
                <p className="mt-1 text-3xl font-extrabold">{formatMetric(primaryKey, mean)}</p>
                <p className="mt-1 text-sm text-muted">{folds.length ? `Average across ${folds.length} folds within the training data.` : 'No fold scores were saved for this run.'}</p>
              </div>
            </section>

            <section aria-labelledby="holdout-details">
              <h2 id="holdout-details" className="mb-3 text-lg font-bold">Held-out metrics</h2>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {Object.entries(metrics.metrics)
                .filter(([key, value]) => key !== primaryKey && key !== 'training_time_s' && typeof value === 'number')
                .map(([k, v]) => (
                  <div key={k} {...explain(metricHelp[k] ?? `Held-out ${k.replace(/_/g, " ")} score.`)} className="bg-surface border border-border rounded-2xl p-5 flex flex-col justify-center relative overflow-hidden group hover:border-brand-500/50 hover:shadow-md transition-all">
                    <div className="absolute top-0 right-0 p-4 opacity-[0.03] group-hover:opacity-10 transition-opacity">
                      <Activity size={48} className="text-brand-500" />
                    </div>
                    <div className="relative z-10">
                      <div className="text-3xl font-extrabold text-foreground tracking-tight mb-1">
                        {formatMetric(k, v as number)}
                      </div>
                      <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">{k.replace(/_/g, ' ')}</div>
                    </div>
                  </div>
                ))
              }
              </div>
            </section>

            {/* Charts Layout */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

              {cmChart && (
                <div className="bg-surface border border-border rounded-3xl p-5 shadow-sm overflow-hidden flex flex-col min-h-[400px]">
                  <h3 {...explain(metricHelp.confusion)} className="font-bold text-sm tracking-widest uppercase text-foreground mb-4 flex items-center gap-2">
                    <LayoutGrid size={16} className="text-brand-500" /> Confusion Matrix
                  </h3>
                  <div className="flex-1 w-full bg-surface-hover/30 rounded-xl relative">
                    <PlotlyChart figure={cmChart} height={350} />
                  </div>
                </div>
              )}

              {rocChart && (
                <div className="bg-surface border border-border rounded-3xl p-5 shadow-sm overflow-hidden flex flex-col min-h-[400px]">
                  <h3 {...explain(metricHelp.roc)} className="font-bold text-sm tracking-widest uppercase text-foreground mb-4 flex items-center gap-2">
                    <Activity size={16} className="text-brand-500" /> ROC Curve
                  </h3>
                  <div className="flex-1 w-full bg-surface-hover/30 rounded-xl relative">
                    <PlotlyChart figure={rocChart} height={350} />
                  </div>
                </div>
              )}

              {fiChart && (
                <div className={cn("bg-surface border border-border rounded-3xl p-5 shadow-sm overflow-hidden flex flex-col min-h-[400px]", (rocChart && cmChart) ? "lg:col-span-2" : "lg:col-span-1")}>
                  <h3 {...explain(metricHelp.importance)} className="font-bold text-sm tracking-widest uppercase text-foreground mb-4 flex items-center gap-2">
                    <BarChart2 size={16} className="text-brand-500" /> Feature Importance
                  </h3>
                  <div className="flex-1 w-full bg-surface-hover/30 rounded-xl relative">
                    <PlotlyChart figure={fiChart} height={rocChart && cmChart ? 400 : 350} />
                  </div>
                </div>
              )}
            </div>

            {/* Additional Insights */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

              {mean != null && deviation != null && (
                <div className="bg-surface border border-border rounded-3xl p-6 shadow-sm">
                  <h3 {...explain(metricHelp.cv)} className="font-bold text-sm tracking-widest uppercase text-foreground mb-6 flex items-center gap-2">
                    <Activity size={16} className="text-emerald-500" /> Cross-Validation Scores
                  </h3>
                  <div className="space-y-4">
                    {folds.map((score, i) => (
                      <div {...explain(`Validation score for fold ${i + 1} of the training data.`)} key={i} className="flex items-center gap-4">
                        <span className="text-xs font-bold text-slate-500 w-14 tracking-wider uppercase">Fold {i + 1}</span>
                        <div className="flex-1 h-3 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${Math.max(0, Math.min(100, score * 100))}%` }}
                            transition={{ duration: 1, delay: i * 0.1 }}
                            className="h-full bg-emerald-500 rounded-full"
                          />
                        </div>
                        <span className="text-sm font-bold text-foreground w-12 text-right">{formatMetric(primaryKey, score)}</span>
                      </div>
                    ))}

                    <div {...explain("The mean fold score plus or minus one standard deviation.")} className="pt-5 mt-5 border-t border-border flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-bold uppercase text-muted">Mean ± standard deviation</span>
                      <span className="text-sm font-bold text-emerald-700 dark:text-emerald-300">
                        {formatMetric(primaryKey, mean)} ± {formatMetric(primaryKey, deviation)}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>

          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
