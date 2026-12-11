export function help(text: string) {
  return { 'data-help': text, 'aria-description': text }
}

export function explain(text: string) {
  return { ...help(text), tabIndex: 0 }
}

export const uploadHelp = 'Open Upload to add a file or load a sample dataset.'
export const preprocessHelp = 'Open Preprocess to prepare the data and select the target and inputs.'
export const trainingHelp = 'Open Train to select an algorithm and start a training run.'
export const taskHelp = 'Classification predicts a category. Regression predicts a number.'
export const evaluationHelp = 'Choose how to set aside rows for the final evaluation.'
export const chooseRunHelp = 'Choose a completed run to enable this option.'

export const taskOptions = [
  { value: 'classification', label: 'Classification', description: 'Predict a category, such as a flower species.' },
  { value: 'regression', label: 'Regression', description: 'Predict a number, such as a house price.' },
]

export const splitOptions = [
  { value: 'random', label: 'Random', description: 'Randomly set aside rows from the dataset for evaluation.' },
  { value: 'time', label: 'Chronological', description: 'Train on earlier rows and evaluate on later rows.' },
  { value: 'group', label: 'Group by column', description: 'Keep rows with the same group together so they cannot appear on both sides of the split.' },
]

export function splitColumnOptions(columns: string[], features: string[], target: string | null, strategy: string) {
  return columns.filter(column => !features.includes(column) && column !== target).map(column => ({
    value: column,
    label: column,
    description: strategy === 'time' ? `Use ${column} to order rows from earliest to latest.` : `Keep rows with the same ${column} together.`,
  }))
}

const modelDescriptions: Record<string, string> = {
  random_forest: 'Combine many decision trees trained on different samples of the data.',
  gradient_boosting: 'Build trees in sequence so each new tree improves on earlier errors.',
  xgboost: 'Use an optimized form of gradient-boosted decision trees.',
  lightgbm: 'Use efficient gradient-boosted trees designed to train quickly on larger datasets.',
  logistic_regression: 'Estimate class probabilities from a linear combination of the inputs.',
  ridge: 'Predict a number with a linear model that penalizes large coefficients.',
  svm: 'Find a wide boundary between classes, or fit a regression curve within an error margin.',
  decision_tree: 'Split rows using a series of rules on the input features.',
  knn: 'Make a prediction from the most similar training rows.',
  naive_bayes: 'Estimate class probabilities assuming the features are independent within each class.',
}

export function modelHelp(name: string) {
  return modelDescriptions[name] ?? `Select the ${name.replace(/_/g, ' ')} algorithm.`
}

export function runLabel(run: { run_id: string, model_name: string, started_at?: string }) {
  const name = ({ xgboost: 'XGBoost', lightgbm: 'LightGBM', svm: 'SVM', knn: 'KNN' } as Record<string, string>)[run.model_name]
    ?? run.model_name.replace(/_/g, ' ').replace(/\b\w/g, letter => letter.toUpperCase())
  const timestamp = run.started_at
  const date = timestamp && new Date(/[Zz]|[+-]\d{2}:\d{2}$/.test(timestamp) ? timestamp : `${timestamp}Z`)
  const time = date && !Number.isNaN(date.valueOf())
    ? new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'medium' }).format(date)
    : null
  return [name, run.run_id.slice(0, 8), time].filter(Boolean).join(' · ')
}

export function runOption(run: { run_id: string, model_name: string, started_at?: string }) {
  const label = runLabel(run)
  return { value: run.run_id, label, description: `Select ${label}.` }
}

export const metricHelp: Record<string, string> = {
  accuracy: 'The share of held-out rows classified correctly.',
  precision: 'Of the rows predicted as a class, the share that really belong to it.',
  precision_weighted: 'Precision averaged across classes, weighted by the number of held-out examples in each class.',
  recall: 'Of the rows actually in a class, the share the model found.',
  recall_weighted: 'Recall averaged across classes, weighted by the number of held-out examples in each class.',
  f1: 'A single score that balances precision and recall.',
  f1_weighted: 'F1 averaged across classes, weighted by the number of held-out examples in each class.',
  f1_macro: 'F1 averaged across classes, giving every class equal weight.',
  auc_roc: 'How well the model ranks classes across thresholds on held-out rows.',
  log_loss: 'How far predicted probabilities are from the true labels. Confident mistakes cost more.',
  mcc: 'Agreement between predicted and true labels, taking all outcomes into account. Higher is better.',
  r2: 'How much variation in the held-out target the model explains. A negative value is possible.',
  mae: 'Average absolute error on held-out rows, in the target’s original units.',
  rmse: 'Root mean squared error on held-out rows. Larger errors count more.',
  mse: 'Average squared error on held-out rows, in squared target units.',
  mape: 'Average absolute error as a percentage of the true values used in the calculation.',
  cv: 'Scores from separate validation folds within the training data.',
  cv_sd: 'How much the cross-validation scores vary from fold to fold.',
  confusion: 'Compare the true and predicted classes to see which classes the model mixes up.',
  roc: 'See how true-positive and false-positive rates change across thresholds.',
  importance: 'See which inputs the fitted model relied on most by its built-in importance measure.',
}
