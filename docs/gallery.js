const gallery = document.querySelector('.screenshot-grid')
const viewer = document.querySelector('#screenshot-viewer')

if (gallery && viewer && typeof viewer.showModal === 'function') {
  const links = Array.from(gallery.querySelectorAll('.screenshot-card a'))
  const image = viewer.querySelector('.viewer-image')
  const stage = viewer.querySelector('.viewer-stage')
  const title = viewer.querySelector('#viewer-title')
  const caption = viewer.querySelector('#viewer-caption')
  const counter = viewer.querySelector('.viewer-counter')
  const zoom = viewer.querySelector('.viewer-zoom')
  const close = viewer.querySelector('.viewer-close')
  const status = viewer.querySelector('.viewer-status')
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
  let activeIndex = 0
  let opener
  let scrollPosition
  let gesture
  let request = 0
  let transition

  function setZoom(expanded) {
    stage.classList.toggle('is-zoomed', expanded)
    zoom.textContent = expanded ? 'Fit to screen' : 'Zoom to full size'
    zoom.setAttribute('aria-pressed', String(expanded))
    stage.scrollTo(0, 0)
  }

  async function showImage(index) {
    activeIndex = (index + links.length) % links.length
    const link = links[activeIndex]
    const card = link.closest('figure')
    const thumbnail = link.querySelector('img')
    const currentRequest = ++request
    setZoom(false)
    status.textContent = 'Loading screenshot…'
    zoom.disabled = true
    stage.setAttribute('aria-busy', 'true')
    const preview = new Image()
    preview.src = link.href
    let loaded = true
    try {
      await preview.decode()
    } catch {
      loaded = false
    }
    if (currentRequest !== request || !viewer.open) return

    transition?.cancel()
    image.hidden = !loaded
    if (loaded) {
      image.src = preview.src
      image.alt = thumbnail.alt
      if (!reducedMotion.matches) {
        transition = image.animate(
          [{ opacity: 0.45, transform: 'translateY(4px)' }, { opacity: 1, transform: 'translateY(0)' }],
          { duration: 180, easing: 'ease-out' },
        )
      }
    }
    title.textContent = card.querySelector('h3').textContent
    caption.textContent = card.querySelector('figcaption p').textContent
    counter.textContent = (activeIndex + 1) + ' / ' + links.length
    status.textContent = loaded ? '' : 'This screenshot could not load. Use the arrows to view another.'
    zoom.disabled = !loaded
    stage.removeAttribute('aria-busy')
  }

  gallery.addEventListener('click', event => {
    const link = event.target.closest('.screenshot-card a')
    const index = links.indexOf(link)
    if (index < 0 || event.defaultPrevented || event.button !== 0 ||
        event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    opener = link
    scrollPosition = { left: window.scrollX, top: window.scrollY }
    document.documentElement.classList.add('viewer-open')
    image.hidden = true
    viewer.showModal()
    showImage(index)
  })

  viewer.querySelector('.viewer-prev').addEventListener('click', () => showImage(activeIndex - 1))
  viewer.querySelector('.viewer-next').addEventListener('click', () => showImage(activeIndex + 1))
  zoom.addEventListener('click', () => setZoom(!stage.classList.contains('is-zoomed')))
  close.addEventListener('click', () => viewer.close())

  let outsidePress = false
  const outsideImage = element => element === viewer || (element === stage && !stage.classList.contains('is-zoomed'))
  viewer.addEventListener('pointerdown', event => { outsidePress = outsideImage(event.target) })
  viewer.addEventListener('click', event => {
    if (outsidePress && outsideImage(event.target)) viewer.close()
    outsidePress = false
  })
  viewer.addEventListener('close', () => {
    request++
    gesture = undefined
    transition?.cancel()
    document.documentElement.classList.remove('viewer-open')
    opener?.focus({ preventScroll: true })
    if (scrollPosition) window.scrollTo({ ...scrollPosition, behavior: 'instant' })
  })
  viewer.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault()
      showImage(activeIndex + (event.key === 'ArrowLeft' ? -1 : 1))
    }
  })

  stage.addEventListener('touchstart', event => {
    if (event.touches.length !== 1 || stage.classList.contains('is-zoomed')) return
    const touch = event.touches[0]
    gesture = { x: touch.clientX, y: touch.clientY }
  }, { passive: true })
  stage.addEventListener('touchend', event => {
    if (!gesture) return
    const touch = event.changedTouches[0]
    const dx = touch.clientX - gesture.x
    const dy = touch.clientY - gesture.y
    gesture = undefined
    if (Math.abs(dx) >= 45 && Math.abs(dx) > Math.abs(dy) * 1.4) {
      showImage(activeIndex + (dx < 0 ? 1 : -1))
    }
  }, { passive: true })
  stage.addEventListener('touchcancel', () => { gesture = undefined }, { passive: true })
  stage.addEventListener('touchmove', event => {
    if (event.touches.length !== 1) gesture = undefined
  }, { passive: true })
}
