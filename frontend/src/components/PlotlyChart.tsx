import { useEffect, useRef, useState, type CSSProperties } from 'react'
import { useUIStore } from '../store'

const chartHelp: Record<string, string> = {
  'download plot as a png': 'Download this chart as an image.',
  zoom: 'Drag over an area to zoom into it.',
  pan: 'Drag to move the chart while keeping the current scale.',
  'box select': 'Drag a box around points to select them.',
  'lasso select': 'Draw a freehand outline around points to select them.',
  'zoom in': 'Zoom in on the current chart view.',
  'zoom out': 'Zoom out to see more of the chart.',
  autoscale: 'Adjust the axes to fit the data.',
  'reset axes': 'Restore the original axis ranges.',
  'show closest data on hover': 'Show details for the point nearest the pointer.',
  'compare data on hover': 'Compare values from traces at the same axis position.',
  'toggle hover': 'Show or hide data details when pointing at the chart.',
  'toggle spike lines': 'Show or hide lines that connect a hovered point to the axes.',
}

function describeChartButtons(element: HTMLElement) {
  for (const button of element.querySelectorAll<HTMLElement>('.modebar-btn[data-title]:not([data-help])')) {
    const label = button.dataset.title
    if (!label) continue
    const description = chartHelp[label.toLowerCase()] ?? label
    button.setAttribute('role', 'button')
    button.setAttribute('aria-label', label)
    button.setAttribute('data-help', description)
    button.setAttribute('aria-description', description)
    button.tabIndex = 0
  }
}

interface Props {
  figure: Record<string, unknown>
  height?: number
  style?: CSSProperties
}

export default function PlotlyChart({ figure, height = 400, style }: Props) {
  const darkMode = useUIStore(state => state.darkMode)
  const ref = useRef<HTMLDivElement>(null)
  const pending = useRef(Promise.resolve())
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const element = ref.current
    if (!element || !figure) return
    let cancelled = false
    let chart: typeof import('plotly.js-dist-min').default | undefined
    const buttons = new MutationObserver(() => describeChartButtons(element))
    buttons.observe(element, { childList: true, subtree: true })
    setFailed(false)
    pending.current = pending.current.then(async () => {
      if (cancelled) return
      try {
        chart = (await import('plotly.js-dist-min')).default
        if (cancelled) return
        const layout = (figure.layout ?? {}) as Record<string, unknown>
        const ink = darkMode ? '#e2e8f0' : '#1e293b'
        const paper = darkMode ? '#0f172a' : '#ffffff'
        const grid = darkMode ? '#334155' : '#e2e8f0'
        const axes = Object.fromEntries(
          Object.entries({ xaxis: {}, yaxis: {}, ...layout })
            .filter(([name]) => /^(xaxis|yaxis)\d*$/.test(name))
            .map(([name, axis]) => [name, { ...(axis as object), gridcolor: grid, zerolinecolor: grid }]),
        )
        await chart.react(element, Array.isArray(figure.data) ? figure.data : [], {
          ...layout, ...axes, height,
          margin: { t: 40, r: 20, b: 50, l: 60 },
          font: { ...(layout.font as object), color: ink },
          paper_bgcolor: paper,
          plot_bgcolor: paper,
          modebar: { bgcolor: paper, color: darkMode ? '#a5b4fc' : '#475569', activecolor: ink },
        }, { responsive: true, displayModeBar: true, displaylogo: false })
      } catch {
        if (!cancelled) setFailed(true)
      }
    })
    return () => {
      cancelled = true
      buttons.disconnect()
      pending.current = pending.current.then(() => { chart?.purge(element) })
    }
  }, [figure, height, darkMode])

  return <>
    <div ref={ref} style={{ width: '100%', minHeight: failed ? 0 : height, ...style }}
      onKeyDown={event => {
        if ((event.key === 'Enter' || event.key === ' ') && event.target instanceof HTMLElement && event.target.matches('.modebar-btn')) {
          event.preventDefault()
          event.target.click()
        }
      }} />
    {failed && <p role="alert">The chart could not be displayed.</p>}
  </>
}
