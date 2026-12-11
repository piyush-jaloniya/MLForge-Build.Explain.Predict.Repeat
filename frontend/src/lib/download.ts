export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.hidden = true
  document.body.append(link)
  try {
    link.click()
  } finally {
    link.remove()
    // The download may start after click() returns, so keep the URL valid for the browser.
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000)
  }
}
