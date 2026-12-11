import { useEffect, useId, useState, type FormEvent } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useModelStore, useSessionStore, useUIStore } from '../store'
import { getMetrics, predictBatch, predictExamples, predictSingle } from '../api/client'
import DropdownSelect from '../components/DropdownSelect'
import { chooseRunHelp, explain, help, runOption, uploadHelp } from '../lib/optionHelp'
import { isAxiosError } from 'axios'
import { cn } from '../lib/utils'
import {
  Play, Bot, Target, FileText, Download, ListTree, Activity, Rocket, Dices
} from 'lucide-react'

type InputValue = string | number | null

interface Prediction {
  inputs: Record<string, InputValue>
  prediction: string | number
  raw_prediction?: string | number
  prediction_label?: string | null
  confidence?: number | null
  probabilities?: Record<string, number>
}

export default function PredictPage() {
  const runs = useModelStore((s) => s.runs)
  const activeRunId = useModelStore((s) => s.activeRunId)
  const setActiveRun = useModelStore((s) => s.setActiveRun)
  const metricsMap = useModelStore((s) => s.metrics)
  const setMetrics = useModelStore((s) => s.setMetrics)
  const session = useSessionStore((s) => s.session)
  const notify = useUIStore((s) => s.notify)

  const completedRuns = runs.filter((r) => r.status === 'complete')
  const runId = completedRuns.find(run => run.run_id === activeRunId)?.run_id ?? completedRuns[0]?.run_id ?? ''
  const [inputs, setInputs] = useState<Record<string, string>>({})
  const [result, setResult] = useState<Prediction | null>(null)
  const [predictionError, setPredictionError] = useState('')
  const [allowMissing, setAllowMissing] = useState(false)
  const formId = useId()
  const [loading, setLoading] = useState(false)
  const [mode, setMode] = useState<'single' | 'batch' | 'random'>('single')
  const [batchFile, setBatchFile] = useState<File | null>(null)
  const [batchDownloadUrl, setBatchDownloadUrl] = useState('')
  const [batchDownloadName, setBatchDownloadName] = useState('')
  const [batchPreview, setBatchPreview] = useState<{ columns: string[]; rows: Record<string, string>[]; title: string } | null>(null)

  const currentMetrics = runId ? metricsMap[runId] : null
  const featureCols = currentMetrics?.feature_cols ?? []
  const featureTypes = currentMetrics?.feature_types ?? {}

  useEffect(() => {
    if (!runId || currentMetrics) return
    let mounted = true
    getMetrics(runId).then(response => {
      if (mounted) setMetrics(runId, response.data)
    }).catch(() => {
      if (mounted) notify('error', 'Could not load this model’s input schema')
    })
    return () => { mounted = false }
  }, [runId, currentMetrics, setMetrics, notify])
  const activeModel = completedRuns.find(r => r.run_id === runId)
  const classProbabilities = Object.entries(result?.probabilities ?? {}).sort(([, a], [, b]) => b - a)
  const previewHasManyColumns = (batchPreview?.columns.length || 0) > 8

  useEffect(() => {
    return () => {
      if (batchDownloadUrl) URL.revokeObjectURL(batchDownloadUrl)
    }
  }, [batchDownloadUrl])

  useEffect(() => {
    setResult(null)
    setInputs({})
    setPredictionError('')
    setAllowMissing(false)
    setBatchFile(null)
    setBatchPreview(null)
    if (batchDownloadUrl) {
      URL.revokeObjectURL(batchDownloadUrl)
      setBatchDownloadUrl('')
      setBatchDownloadName('')
    }
  }, [mode, runId])

  const predict = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (loading || !session || !runId || !featureCols.length) return
    setPredictionError('')
    setResult(null)

    const missing = featureCols.filter(col => !inputs[col]?.trim())
    if (missing.length === featureCols.length) {
      setPredictionError('Enter at least one feature value to make a prediction.')
      return
    }
    if (missing.length && !allowMissing) {
      setPredictionError(`Enter a value for ${missing.join(', ')} or choose to send blank fields as missing.`)
      return
    }
    const row: Record<string, InputValue> = Object.fromEntries(featureCols.map(col => {
      const value = inputs[col]?.trim()
      return [col, !value ? null : featureTypes[col] === 'text' ? inputs[col] : Number(value)]
    }))

    setLoading(true)
    try {
      const response = await predictSingle(session.session_id, runId, row)
      setResult(response.data)
    } catch (error) {
      const detail = isAxiosError<{ detail?: string }>(error) ? error.response?.data?.detail : null
      setPredictionError(typeof detail === 'string' ? detail : 'Prediction failed. Check your inputs and try again.')
    } finally {
      setLoading(false)
    }
  }

  const doBatchPrediction = async (fileToScore?: File) => {
    if (!session || !runId) { notify('error', 'Select a trained model'); return }
    setLoading(true)
    try {
      const res = fileToScore
        ? await predictBatch(runId, session.session_id, fileToScore)
        : await predictExamples(session.session_id, runId)
      const prefix = fileToScore ? 'batch' : 'examples'
      const blob = res.data as Blob
      const csvText = await blob.text()
      if (batchDownloadUrl) URL.revokeObjectURL(batchDownloadUrl)
      const url = URL.createObjectURL(blob)
      setBatchDownloadUrl(url)
      setBatchDownloadName(`${prefix}_${runId.slice(0, 8)}.csv`)
      setBatchPreview(parseCsvPreview(csvText, `${prefix === 'examples' ? 'Training Sample' : 'Batch Prediction'} Results`))
      notify('success', 'Batch predictions ready for download')
    } catch (e: any) {
      notify('error', e?.response?.data?.detail || 'Batch prediction failed')
    } finally {
      setLoading(false)
    }
  }

  const predictFromFile = () => {
    if (!batchFile) { notify('error', 'Choose a CSV file to predict'); return }
    doBatchPrediction(batchFile)
  }

  const predictRandom = () => { void doBatchPrediction() }

  const parseCsvPreview = (csvText: string, title: string) => {
    const records: string[][] = []
    let row: string[] = []
    let cell = ''
    let quoted = false
    for (let i = 0; i < csvText.length && records.length < 11; i++) {
      const char = csvText[i]
      if (char === '"') {
        if (quoted && csvText[i + 1] === '"') {
          cell += '"'
          i++
        } else {
          quoted = !quoted
        }
      } else if (!quoted && char === ',') {
        row.push(cell)
        cell = ''
      } else if (!quoted && (char === '\n' || char === '\r')) {
        if (char === '\r' && csvText[i + 1] === '\n') i++
        records.push([...row, cell])
        row = []
        cell = ''
      } else {
        cell += char
      }
    }
    if (records.length < 11 && (row.length || cell.length)) records.push([...row, cell])
    const [columns = [], ...body] = records
    const rows = body.map(values => Object.fromEntries(
      columns.map((column, index) => [column, values[index] ?? ''])
    ))
    return { columns, rows, title }
  }

  const isHighlightedPreviewColumn = (column: string) => /prediction|confidence/i.test(column)

  const renderBatchPreviewCard = (subtitle: string) => batchPreview && (
    <div className="bg-surface border border-border rounded-3xl p-5 shadow-sm text-left">
      <div className="flex items-center justify-between gap-3 mb-4">
        <div>
          <h4 className="text-sm font-bold uppercase tracking-wider text-foreground">{batchPreview.title}</h4>
          <p className="text-xs text-slate-500 mt-1">{subtitle}</p>
        </div>
        <span className="text-[11px] font-semibold text-slate-500 bg-surface-hover border border-border px-2 py-0.5 rounded-full">
          {batchPreview.rows.length} rows
        </span>
      </div>

      <div className="overflow-auto rounded-2xl border border-border custom-scrollbar">
        <table className={cn('w-full text-left text-xs', previewHasManyColumns ? 'min-w-[960px]' : 'min-w-full table-fixed')}>
          <thead className="bg-surface-hover/50">
            <tr>
              {batchPreview.columns.map((col) => {
                const highlighted = isHighlightedPreviewColumn(col)
                return (
                  <th
                    key={col}
                    className={cn(
                      'px-3 py-2.5 font-bold uppercase tracking-wider border-b border-border/70 text-[11px]',
                      highlighted ? 'text-brand-600 dark:text-brand-300 bg-brand-500/5' : 'text-slate-500'
                    )}
                  >
                    {col}
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody className="divide-y divide-border/50 bg-surface">
            {batchPreview.rows.map((row, rowIndex) => (
              <tr key={rowIndex} className={cn('transition-colors', rowIndex === 0 ? 'bg-brand-500/5' : 'hover:bg-surface-hover/50')}>
                {batchPreview.columns.map((col) => {
                  const highlighted = isHighlightedPreviewColumn(col)
                  return (
                    <td
                      key={col}
                      className={cn(
                        'px-3 py-2.5 font-medium text-[12px] break-words',
                        highlighted ? 'text-brand-600 dark:text-brand-300 bg-brand-500/5' : 'text-foreground/85'
                      )}
                    >
                      {row[col]}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )

  if (!session) {
    return (
      <div className="min-h-full flex flex-col items-center justify-center p-6 text-center">
        <div className="w-16 h-16 bg-brand-500/10 text-brand-500 rounded-full flex items-center justify-center mb-4">
          <Play size={32} />
        </div>
        <h2 className="text-xl font-bold text-foreground">No dataset loaded</h2>
        <p className="text-slate-500 mb-6 mt-1 text-sm">Upload a dataset and train a model before making predictions.</p>
        <a {...help(uploadHelp)} href="/" className="px-6 py-2 bg-brand-500 hover:bg-brand-600 text-white rounded-xl font-medium transition-colors border border-transparent shadow-sm">
          Upload Dataset
        </a>
      </div>
    )
  }

  return (
    <div className="p-6 md:p-10 max-w-7xl mx-auto space-y-6">

      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 bg-surface border border-border p-6 rounded-3xl shadow-sm">
        <div>
          <h1 className="text-3xl font-bold text-foreground tracking-tight flex items-center gap-3">
            <Rocket className="text-brand-500" size={32} />
            Live Predictions
          </h1>
          <p className="text-slate-500 mt-2 font-medium">Deploy your trained models instantly for single queries or batch scoring.</p>
        </div>

        {/* Run Selector */}
        <div className="flex flex-col gap-2 min-w-[250px]">
          <label className="text-[10px] font-bold text-slate-500 uppercase tracking-widest pl-1">Target Model</label>
          <DropdownSelect
            value={runId}
            onChange={setActiveRun}
            ariaLabel="Target model"
            description="Choose the fitted model and preprocessing pipeline to use."
            disabledDescription={loading ? 'Wait for the current prediction to finish.' : chooseRunHelp}
            icon={<Bot size={16} />}
            placeholder="No models trained"
            disabled={loading || completedRuns.length === 0}
            options={completedRuns.map(run => runOption(run))}
            buttonClassName="w-full"
          />
        </div>
      </div>

      {/* Mode Toggle */}
      <div className="flex gap-2 p-1.5 bg-surface-hover border border-border rounded-2xl w-fit flex-wrap">
        <button
          {...help("Enter the original input values for one row.")} onClick={() => setMode('single')} aria-pressed={mode === 'single'} aria-disabled={loading}
          className={cn(
            "flex items-center gap-2 px-6 py-2.5 rounded-xl text-sm font-bold transition-all",
            mode === 'single'
              ? "bg-brand-500 text-white shadow-sm border border-brand-400"
              : "text-slate-500 hover:text-foreground border border-transparent"
          )}
        >
          <Target size={16} /> Single Prediction
        </button>
        <button
          {...help("Score the rows in a CSV with the saved model.")} onClick={() => setMode('batch')} aria-pressed={mode === 'batch'} aria-disabled={loading}
          className={cn(
            "flex items-center gap-2 px-6 py-2.5 rounded-xl text-sm font-bold transition-all",
            mode === 'batch'
              ? "bg-brand-500 text-white shadow-sm border border-brand-400"
              : "text-slate-500 hover:text-foreground border border-transparent"
          )}
        >
          <ListTree size={16} /> Batch Prediction
        </button>
        <button
          {...help("Score up to ten saved training rows to try the model.")} onClick={() => setMode('random')} aria-pressed={mode === 'random'} aria-disabled={loading}
          className={cn(
            "flex items-center gap-2 px-6 py-2.5 rounded-xl text-sm font-bold transition-all",
            mode === 'random'
              ? "bg-brand-500 text-white shadow-sm border border-brand-400"
              : "text-slate-500 hover:text-foreground border border-transparent"
          )}
        >
          <Dices size={16} /> Training Samples
        </button>
      </div>

      <AnimatePresence mode="wait">
        {mode === 'single' && (
          <motion.div
            key="single"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
            className="grid grid-cols-1 md:grid-cols-12 gap-8"
          >
            {/* Input Form */}
            <div className="col-span-1 md:col-span-7 bg-surface border border-border rounded-3xl p-6 shadow-sm">
              <h3 className="font-bold text-foreground text-sm tracking-wide uppercase mb-6 flex items-center gap-2">
                <ListTree size={18} className="text-brand-500" /> Feature Inputs
              </h3>

              {featureCols.length === 0 ? (
                <div className="py-10 text-center text-slate-400 font-medium">Select a trained model to see required inputs.</div>
              ) : (
                <form className="space-y-6" onSubmit={predict} aria-describedby={`${formId}-instructions`}>
                  <p id={`${formId}-instructions`} className="text-sm text-muted">Enter the original feature values. The saved pipeline applies preprocessing.</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-h-[500px] overflow-y-auto custom-scrollbar pr-2">
                    {featureCols.map((col, index) => (
                      <div key={col} className="space-y-1.5 focus-within:text-brand-500">
                        <label htmlFor={`${formId}-${index}`} className="block text-xs font-bold text-muted uppercase tracking-wider">{col}</label>
                        <input
                          id={`${formId}-${index}`}
                          {...help(`Enter the original ${col} value. The saved pipeline applies preprocessing.`)} type={featureTypes[col] === 'text' ? 'text' : 'number'} step="any" value={inputs[col] ?? ''}
                          onChange={event => { setPredictionError(''); setInputs(prev => ({ ...prev, [col]: event.target.value })) }}
                          className="w-full px-4 py-3 bg-surface-hover border border-border focus:border-brand-500 rounded-xl text-sm font-medium focus:outline-none transition-colors focus:ring-2 focus:ring-brand-500/20"
                        />
                      </div>
                    ))}
                  </div>

                  <label className="flex items-start gap-2 text-sm">
                    <input type="checkbox" className="mt-1" checked={allowMissing}
                      {...help('Send blank inputs as missing values if the saved pipeline supports them.')}
                      onChange={event => { setAllowMissing(event.target.checked); setPredictionError('') }} />
                    <span>Send blank fields as missing <span className="block text-xs text-muted">The saved pipeline determines whether the model accepts missing values.</span></span>
                  </label>
                  {predictionError && <p role="alert" className="rounded-lg border border-rose-500/40 p-3 text-sm text-rose-700 dark:text-rose-300">{predictionError}</p>}
                  <button type="submit"
                    {...help(loading ? "Prediction is running." : "Predict the result for this row with the saved model and preprocessing.")} aria-disabled={loading}
                    className={cn(
                      "w-full py-4 rounded-xl font-extrabold flex items-center justify-center gap-2 transition-all shadow-md active:scale-[0.98] text-base",
                      (loading || !runId)
                        ? "bg-slate-200 dark:bg-slate-800 text-slate-400 cursor-not-allowed"
                        : "bg-brand-500 hover:bg-brand-600 text-white shadow-brand-500/25 border border-brand-400"
                    )}
                  >
                    {loading ? 'Computing Output...' : 'Generate Prediction'}
                  </button>
                </form>
              )}
            </div>

            {/* Results Sidebar */}
            <div className="col-span-1 md:col-span-5 flex flex-col gap-6">

              <div className="bg-brand-500/5 border border-brand-500/20 rounded-3xl p-6 relative overflow-hidden shadow-inner flex-1 min-h-[300px] flex flex-col">
                <h3 className="font-bold text-brand-600 dark:text-brand-400 text-sm tracking-wide uppercase mb-6 flex items-center gap-2">
                  <Target size={18} /> Prediction Result Output
                </h3>

                <div className="flex-1 flex flex-col items-center justify-center">
                  {!result ? (
                    <div className="text-muted text-center space-y-3" role={loading ? 'status' : undefined}>
                      <Activity size={48} className="mx-auto opacity-20" />
                      <p className="text-sm font-medium max-w-[200px]">{loading ? 'Scoring the submitted row…' : 'Fill in the features to see the predicted result.'}</p>
                    </div>
                  ) : (
                    <motion.div initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} className="w-full space-y-6">

                      <div className="bg-surface rounded-2xl p-6 border-2 border-brand-500/30 text-center shadow-lg shadow-brand-500/5 relative overflow-hidden">
                        <div className="absolute top-0 right-0 p-3 opacity-5 pointer-events-none">
                          <Target size={64} />
                        </div>
                        <div className="text-xs font-bold text-slate-500 uppercase tracking-widest mb-2">Estimated Target</div>
                        <div role="status" className="text-4xl font-extrabold text-foreground tracking-tight drop-shadow-sm">
                          {result.prediction_label ?? String(result.prediction)}
                        </div>
                        {result.prediction_label != null && String(result.prediction_label) !== String(result.raw_prediction ?? result.prediction) && (
                          <div className="text-xs font-medium text-slate-400 mt-2">
                            Raw output: {String(result.raw_prediction ?? result.prediction)}
                          </div>
                        )}
                      </div>

                      <div className="rounded-xl border border-border bg-surface p-4">
                        <h4 className="mb-2 text-sm font-semibold">Submitted inputs</h4>
                        <dl className="grid gap-2 text-sm">
                          {Object.entries(result.inputs).map(([column, value]) => (
                            <div key={column} className="flex justify-between gap-3">
                              <dt className="min-w-0 break-words text-muted">{column}</dt>
                              <dd className="min-w-0 break-words text-right font-medium">{value ?? 'Missing'}</dd>
                            </div>
                          ))}
                        </dl>
                      </div>
                      {result.confidence != null && (
                        <div {...explain("The model’s reported probability for the predicted class when available.")} className="bg-emerald-500/10 border border-emerald-500/20 rounded-2xl p-4 flex justify-between items-center">
                          <span className="text-xs font-bold text-emerald-600 dark:text-emerald-400 uppercase tracking-widest">Model Confidence</span>
                          <span className="text-2xl font-extrabold text-emerald-600 dark:text-emerald-400">
                            {(result.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      )}

                      {result.probabilities && (
                        <div className="bg-surface border border-border rounded-xl p-4 space-y-3">
                          <h4 className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mb-2">Discrete Probabilities</h4>
                          {classProbabilities.map(([cls, prob]) => {
                              const isTop = cls === (result.prediction_label ?? classProbabilities[0]?.[0])
                              return (
                                <div key={cls} className="space-y-1.5">
                                  <div className="flex justify-between items-center text-xs">
                                    <span className={cn(isTop ? "font-bold text-foreground" : "font-medium text-slate-500")}>{cls}</span>
                                    <span className={cn(isTop ? "font-bold text-brand-500" : "font-medium text-slate-400")}>{(prob * 100).toFixed(1)}%</span>
                                  </div>
                                  <div className="h-1.5 bg-slate-100 dark:bg-slate-800 rounded-full overflow-hidden">
                                    <motion.div
                                      initial={{ width: 0 }} animate={{ width: `${prob * 100}%` }} transition={{ duration: 0.5 }}
                                      className={cn("h-full rounded-full", isTop ? "bg-brand-500" : "bg-slate-400")}
                                    />
                                  </div>
                                </div>
                              )
                            })}
                        </div>
                      )}
                    </motion.div>
                  )}
                </div>
              </div>
            </div>
          </motion.div>
        )}

        {mode === 'batch' && (
          <motion.div
            key="batch"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
            className="bg-surface border border-border rounded-3xl p-8 shadow-sm flex flex-col md:flex-row gap-8"
          >
            <div className="flex-1">
              <h3 className="font-bold text-foreground text-sm tracking-wide uppercase mb-6 flex items-center gap-2">
                <FileText size={18} className="text-brand-500" /> Batch Processing
              </h3>

              <div className="bg-surface-hover/50 border border-border border-dashed rounded-2xl p-8 text-center relative group">
                <div className="w-16 h-16 bg-surface border border-border shadow-sm rounded-full flex items-center justify-center mx-auto mb-4 group-hover:scale-110 group-hover:border-brand-500 transition-all duration-300">
                  <FileText size={24} className="text-brand-500" />
                </div>
                <h4 className="text-lg font-bold text-foreground mb-1">Upload CSV Target Data</h4>
                <p className="text-sm text-slate-500 mb-6 max-w-sm mx-auto">
                  Provide a CSV file containing identical feature columns to the training set. The model will score all rows.
                </p>

                <label className="inline-flex items-center gap-2 px-6 py-3 bg-foreground text-background hover:bg-foreground/90 font-bold rounded-xl cursor-pointer transition-colors shadow-sm focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-brand-500"
                  {...help('Choose a CSV with the original input columns expected by this run.')}>
                  Select File
                  <input type="file" accept=".csv,text/csv" onChange={e => setBatchFile(e.target.files?.[0] || null)}
                    className="sr-only" aria-label="Select File" {...help('Choose a CSV with the original input columns expected by this run.')} />
                </label>

                {batchFile && (
                  <div className="mt-4 inline-flex items-center gap-2 px-4 py-2 bg-brand-500/10 text-brand-600 dark:text-brand-400 rounded-lg text-sm font-semibold border border-brand-500/20">
                    <Target size={16} /> {batchFile.name}
                  </div>
                )}
              </div>
            </div>

            <div className="w-px bg-border hidden md:block" />

            <div className="flex-1 flex flex-col justify-center space-y-6">
              <div className="space-y-4">
                {!batchFile && <p className="text-sm text-muted">Select a CSV to enable batch prediction.</p>}
                <button
                  {...help(loading ? "Prediction is running." : !runId ? chooseRunHelp : !batchFile ? "Select a CSV to enable batch prediction." : "Apply the saved pipeline and model to each row in the selected CSV.")} onClick={predictFromFile} aria-disabled={loading || !runId || !batchFile}
                  className={cn(
                    "w-full py-4 rounded-xl font-extrabold flex items-center justify-center gap-2 transition-all shadow-md active:scale-[0.98] text-base",
                    (!runId || loading || !batchFile)
                      ? "bg-slate-200 dark:bg-slate-800 text-slate-400 cursor-not-allowed"
                      : "bg-brand-500 hover:bg-brand-600 text-white shadow-brand-500/25 border border-brand-400"
                  )}
                >
                  {loading ? 'Processing Batch Inference...' : 'Run Batch Inference'}
                </button>

                <AnimatePresence>
                  {batchDownloadUrl && (
                    <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }}>
                      <a
                        {...help('Download the scored rows with their predictions as a CSV.')} href={batchDownloadUrl} download={batchDownloadName}
                        className="w-full flex items-center justify-center gap-2 py-4 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 font-bold rounded-xl border border-emerald-500/20 transition-colors shadow-inner"
                      >
                        <Download size={18} /> Download Computed CSV
                      </a>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
          </motion.div>
        )}

        {mode === 'random' && (
          <motion.div
            key="random"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }}
            className="bg-surface border border-border rounded-3xl p-8 shadow-sm flex flex-col md:min-h-[300px]"
          >
            <div className="text-center">
              <h3 className="font-bold text-foreground text-sm tracking-wide uppercase mb-4 flex items-center justify-center gap-2">
                <Dices size={18} className="text-brand-500" /> Score Training Samples
              </h3>

              <p className="text-slate-500 max-w-md mx-auto mb-8 font-medium">
                Score up to 10 original training examples to see how this model handles realistic inputs.
              </p>
            </div>

            <div className="space-y-5 w-full max-w-5xl mx-auto">
              <button
                {...help(loading ? "Prediction is running." : !runId ? chooseRunHelp : "Score up to ten saved training rows without uploading a file.")} onClick={predictRandom} aria-disabled={loading || !runId}
                className={cn(
                  "w-full max-w-sm mx-auto py-4 rounded-xl font-extrabold flex items-center justify-center gap-2 transition-all shadow-md active:scale-[0.98] text-base",
                  (!runId || loading)
                    ? "bg-slate-200 dark:bg-slate-800 text-slate-400 cursor-not-allowed"
                    : "bg-brand-500 hover:bg-brand-600 text-white shadow-brand-500/25 border border-brand-400"
                )}
              >
                {loading ? 'Scoring training examples…' : 'Score Training Examples'}
              </button>

              {renderBatchPreviewCard('Saved training rows and model outputs, previewed before download.')}

              <AnimatePresence>
                {batchDownloadUrl && (
                  <motion.div initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }}>
                    <a
                      {...help('Download the scored rows with their predictions as a CSV.')} href={batchDownloadUrl} download={batchDownloadName}
                      className="w-full max-w-sm mx-auto flex items-center justify-center gap-2 py-4 mt-2 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-600 dark:text-emerald-400 font-bold rounded-xl border border-emerald-500/20 transition-colors shadow-inner"
                    >
                      <Download size={18} /> Download Computed CSV
                    </a>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

    </div>
  )
}
