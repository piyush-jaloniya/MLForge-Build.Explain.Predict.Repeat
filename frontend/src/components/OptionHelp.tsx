import { createContext, useContext, useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { CircleHelp } from 'lucide-react'
import { cn } from '../lib/utils'
import { help } from '../lib/optionHelp'

const HelpMode = createContext({ enabled: false, toggle: () => {} })

function findOption(target: EventTarget | null) {
  return target instanceof Element ? target.closest<HTMLElement>('[data-help]') : null
}

export function OptionHelpProvider({ children }: { children: ReactNode }) {
  const [enabled, setEnabled] = useState(false)
  const tooltipId = useId()
  const bubbleRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const bubble = bubbleRef.current
    if (!bubble) return
    let anchor: HTMLElement | null = null
    let hovered: HTMLElement | null = null
    let oldDescription: string | null = null
    let keyboard = true
    let lastEscapeAt = -Infinity
    let timer: ReturnType<typeof setTimeout> | undefined
    const textChanges = new MutationObserver(() => position())

    const hide = () => {
      clearTimeout(timer)
      textChanges.disconnect()
      if (bubble.matches(':popover-open')) bubble.hidePopover()
      if (anchor) {
        if (oldDescription) anchor.setAttribute('aria-describedby', oldDescription)
        else anchor.removeAttribute('aria-describedby')
      }
      anchor = null
    }

    const position = () => {
      if (!anchor) return
      if (!anchor.isConnected || !anchor.dataset.help) { hide(); return }
      const rect = anchor.getBoundingClientRect()
      if (!rect.width || !rect.height || rect.bottom < 0 || rect.top > window.innerHeight) { hide(); return }
      bubble.textContent = anchor.dataset.help
      const width = bubble.offsetWidth
      const height = bubble.offsetHeight
      const gap = 8
      const beside = anchor.matches('nav a, [role="option"], [data-help-opens-menu]')
      let left = beside && rect.right + gap + width <= window.innerWidth
        ? rect.right + gap
        : rect.left + (rect.width - width) / 2
      let top = beside && left === rect.right + gap
        ? rect.top + (rect.height - height) / 2
        : rect.bottom + gap
      if (top + height > window.innerHeight - gap) top = rect.top - height - gap
      left = Math.max(gap, Math.min(left, window.innerWidth - width - gap))
      bubble.style.left = `${left}px`
      bubble.style.top = `${Math.max(gap, top)}px`
    }

    const show = (target: HTMLElement) => {
      clearTimeout(timer)
      if (!target.isConnected) return
      if (anchor !== target) {
        hide()
        anchor = target
        oldDescription = anchor.getAttribute('aria-describedby')
        textChanges.observe(anchor, { attributes: true, attributeFilter: ['data-help'] })
      }
      if (!bubble.matches(':popover-open')) bubble.showPopover()
      position()
      if (anchor) anchor.setAttribute('aria-describedby', [oldDescription, tooltipId].filter(Boolean).join(' '))
    }

    const move = (event: PointerEvent) => {
      if (event.pointerType === 'touch' || enabled) return
      const target = findOption(event.target)
      if (!target || target === hovered) return
      hovered = target
      if (anchor === target) { clearTimeout(timer); return }
      hide()
      timer = setTimeout(() => show(target), 300)
    }
    const out = (event: PointerEvent) => {
      const from = findOption(event.target)
      if (!from || from !== hovered || from === findOption(event.relatedTarget)) return
      hovered = null
      clearTimeout(timer)
      if (anchor === from && !(document.activeElement === anchor && keyboard)) timer = setTimeout(hide, 200)
    }
    const focus = (event: FocusEvent) => {
      if (!keyboard || enabled || performance.now() - lastEscapeAt < 100) return
      const target = findOption(event.target)
      if (target) show(target)
    }
    const blur = (event: FocusEvent) => {
      if (!enabled && anchor === findOption(event.target) && anchor !== hovered) hide()
    }
    const pointerDown = (event: PointerEvent) => {
      keyboard = false
      if (!enabled) { hide(); return }
      const target = findOption(event.target)
      if (target && event.target instanceof Element && event.target.matches('input, textarea')) event.preventDefault()
    }
    const click = (event: MouseEvent) => {
      const target = findOption(event.target)
      if (enabled && target && !target.hasAttribute('data-help-toggle')) {
        const opensMenu = target.hasAttribute('data-help-opens-menu') && target.getAttribute('aria-disabled') !== 'true'
        if (opensMenu) {
          // Let the dropdown open first so its choices can also be inspected.
          requestAnimationFrame(() => { if (target.isConnected) show(target) })
          return
        }
        event.preventDefault()
        event.stopPropagation()
        show(target)
      } else if (target?.getAttribute('aria-disabled') === 'true') {
        event.preventDefault()
        event.stopPropagation()
        show(target)
      } else if (enabled) {
        hide()
      }
    }
    const keyboardInput = (event: KeyboardEvent) => {
      keyboard = true
      clearTimeout(timer)
      lastEscapeAt = event.key === 'Escape' ? performance.now() : -Infinity
      if (event.key !== 'Escape') return
      const helpOpen = enabled || bubble.matches(':popover-open')
      hide()
      if (helpOpen) {
        event.preventDefault()
        setEnabled(false)
      }
    }
    const keepVisible = () => clearTimeout(timer)
    const leaveBubble = () => { if (!enabled && !hovered && document.activeElement !== anchor) hide() }

    document.addEventListener('pointermove', move)
    document.addEventListener('pointerout', out)
    document.addEventListener('pointerdown', pointerDown, true)
    document.addEventListener('focusin', focus)
    document.addEventListener('focusout', blur)
    document.addEventListener('click', click, true)
    document.addEventListener('keydown', keyboardInput, true)
    window.addEventListener('scroll', position, true)
    window.addEventListener('resize', position)
    bubble.addEventListener('pointerenter', keepVisible)
    bubble.addEventListener('pointerleave', leaveBubble)
    return () => {
      hide()
      document.removeEventListener('pointermove', move)
      document.removeEventListener('pointerout', out)
      document.removeEventListener('pointerdown', pointerDown, true)
      document.removeEventListener('focusin', focus)
      document.removeEventListener('focusout', blur)
      document.removeEventListener('click', click, true)
      document.removeEventListener('keydown', keyboardInput, true)
      window.removeEventListener('scroll', position, true)
      window.removeEventListener('resize', position)
      bubble.removeEventListener('pointerenter', keepVisible)
      bubble.removeEventListener('pointerleave', leaveBubble)
    }
  }, [enabled, tooltipId])

  return (
    <HelpMode.Provider value={{ enabled, toggle: () => setEnabled(value => !value) }}>
      {children}
      <div id={tooltipId} ref={bubbleRef} role="tooltip" popover="manual" className="option-help-bubble"
        data-help-mode={enabled ? "on" : undefined} />
    </HelpMode.Provider>
  )
}

export function OptionHelpToggle({ className }: { className?: string }) {
  const { enabled, toggle } = useContext(HelpMode)
  return (
    <button type="button" aria-label="Option help" aria-pressed={enabled} data-help-toggle onClick={toggle}
      className={cn('option-help-toggle inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-border p-2 text-foreground/75 focus-visible:outline-2 focus-visible:outline-brand-500', className)}
      {...help(enabled ? 'Turn off help to use the controls again.' : 'Turn on help, then tap an option to read about it.')}>
      <CircleHelp size={18} aria-hidden="true" />
      <span>{enabled ? 'Help on' : 'Help'}</span>
    </button>
  )
}
