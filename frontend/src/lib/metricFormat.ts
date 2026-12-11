const proportionMetrics = new Set([
  'accuracy', 'f1', 'f1_macro', 'f1_weighted', 'precision', 'precision_weighted',
  'recall', 'recall_weighted', 'auc_roc',
])

export function primaryMetricKey(taskType: string | undefined) {
  return taskType === 'regression' ? 'r2' : 'accuracy'
}

export function formatMetric(key: string, value: number | null | undefined) {
  if (value == null || !Number.isFinite(value)) return '—'
  if (proportionMetrics.has(key)) return `${(value * 100).toFixed(1)}%`
  if (key === 'mape') return `${value.toFixed(2)}%`
  return value.toLocaleString(undefined, { minimumFractionDigits: 3, maximumFractionDigits: 4 })
}
