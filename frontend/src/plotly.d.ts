declare module 'plotly.js-dist-min' {
  const plotly: {
    react(element: HTMLDivElement, data: unknown[], layout: object, config: object): Promise<unknown>
    purge(element: HTMLDivElement): void
  }
  export default plotly
}
