import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Check, ChevronDown } from 'lucide-react'
import { help } from '../lib/optionHelp'
import { cn } from '../lib/utils'

export interface DropdownOption {
  value: string
  label: string
  description: string
  disabled?: boolean
}

interface DropdownSelectProps {
  id?: string
  value: string
  onChange: (value: string) => void
  options: DropdownOption[]
  placeholder?: string
  ariaLabel: string
  description: string
  disabled?: boolean
  disabledDescription?: string
  icon?: ReactNode
  className?: string
  buttonClassName?: string
}

export default function DropdownSelect({
  id, value, onChange, options, placeholder = 'Select an option', ariaLabel, description,
  disabled, disabledDescription, icon, className, buttonClassName,
}: DropdownSelectProps) {
  const root = useRef<HTMLDivElement>(null)
  const trigger = useRef<HTMLButtonElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const menuId = useId()
  const typed = useRef({ value: '', at: 0 })
  const startingIndex = useRef(-1)
  const [open, setOpen] = useState(false)
  const selectedIndex = options.findIndex(option => option.value === value)
  const selectedLabel = options[selectedIndex]?.label ?? placeholder
  const inactive = disabled || options.length === 0

  const focusOption = (index: number) => {
    const item = list.current?.children.item(index) as HTMLElement | undefined
    item?.focus({ preventScroll: true })
    item?.scrollIntoView({ block: 'nearest' })
  }
  const openMenu = (index: number) => {
    if (inactive) return
    startingIndex.current = index
    setOpen(true)
  }
  const choose = (option: DropdownOption) => {
    if (option.disabled || inactive) return
    setOpen(false)
    trigger.current?.focus()
    if (option.value !== value) onChange(option.value)
  }

  useLayoutEffect(() => {
    const menu = list.current
    const button = trigger.current
    if (!open || !menu || !button) return
    const position = () => {
      const rect = button.getBoundingClientRect()
      const below = window.innerHeight - rect.bottom - 12
      const above = rect.top - 12
      const useAbove = below < 200 && above > below
      menu.style.width = `${rect.width}px`
      menu.style.left = `${rect.left}px`
      menu.style.top = useAbove ? 'auto' : `${rect.bottom + 4}px`
      menu.style.bottom = useAbove ? `${window.innerHeight - rect.top + 4}px` : 'auto'
      menu.style.maxHeight = `${Math.min(288, Math.max(48, useAbove ? above : below))}px`
    }
    position()
    menu.showPopover()
    if (startingIndex.current >= 0) focusOption(startingIndex.current)
    window.addEventListener('resize', position)
    window.addEventListener('scroll', position, true)
    return () => {
      menu.hidePopover()
      window.removeEventListener('resize', position)
      window.removeEventListener('scroll', position, true)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    const outside = (event: PointerEvent) => {
      if (event.target instanceof Node && !root.current?.contains(event.target)) setOpen(false)
    }
    document.addEventListener('pointerdown', outside)
    return () => document.removeEventListener('pointerdown', outside)
  }, [open])

  useEffect(() => { if (inactive) setOpen(false) }, [inactive])

  const handleKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (inactive || event.altKey || event.ctrlKey || event.metaKey) return
    const index = options.findIndex(option => option.value === (document.activeElement as HTMLElement | null)?.dataset.value)
    const current = index >= 0 ? index : selectedIndex
    let next = -1
    switch (event.key) {
      case 'ArrowDown': next = open ? Math.min(options.length - 1, current + 1) : Math.max(0, selectedIndex); break
      case 'ArrowUp': next = open && current >= 0 ? Math.max(0, current - 1) : selectedIndex >= 0 ? selectedIndex : options.length - 1; break
      case 'Home': next = 0; break
      case 'End': next = options.length - 1; break
      case 'Escape':
        if (!open) return
        event.preventDefault()
        event.stopPropagation()
        setOpen(false)
        trigger.current?.focus()
        return
      default: {
        if (event.key.length !== 1 || event.key === ' ') return
        const now = Date.now()
        const letter = event.key.toLocaleLowerCase()
        const previous = now - typed.current.at < 600 ? typed.current.value : ''
        const query = previous === letter ? letter : previous + letter
        typed.current = { value: query, at: now }
        const start = query.length === 1 ? current + 1 : Math.max(0, current)
        for (let offset = 0; offset < options.length; offset++) {
          const candidate = (start + offset) % options.length
          if (options[candidate].label.toLocaleLowerCase().startsWith(query)) { next = candidate; break }
        }
      }
    }
    if (next < 0) return
    event.preventDefault()
    if (open) focusOption(next)
    else openMenu(next)
  }

  return (
    <div ref={root} className={cn('relative min-w-0 max-w-full', className)} onKeyDown={handleKey}
      onBlur={event => { if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) setOpen(false) }}>
      {icon && <span className="pointer-events-none absolute left-3 top-1/2 z-10 -translate-y-1/2 text-foreground/65">{icon}</span>}
      <button type="button" id={id} ref={trigger} aria-label={ariaLabel} aria-disabled={inactive || undefined}
        aria-haspopup="listbox" aria-expanded={open} aria-controls={menuId} data-help-opens-menu
        {...help(inactive ? disabledDescription ?? 'No eligible options are available.' : description)}
        aria-description={inactive ? disabledDescription ?? 'No eligible options are available.' : `Selected: ${selectedLabel}. ${description}`}
        onClick={event => open ? setOpen(false) : openMenu(event.detail === 0 ? Math.max(0, selectedIndex) : -1)}
        className={cn(
          'w-full truncate rounded-xl border border-border bg-surface py-2.5 pr-10 text-left text-sm font-medium text-foreground shadow-sm transition-colors',
          'hover:border-brand-500/50 focus-visible:outline-2 focus-visible:outline-brand-500 aria-disabled:opacity-60',
          icon ? 'pl-9' : 'pl-3',
          buttonClassName,
        )}>
        {selectedLabel}
      </button>
      <ChevronDown size={16} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-foreground/55" />
      <div id={menuId} ref={list} popover="manual" role="listbox" aria-label={ariaLabel} className="option-help-menu custom-scrollbar">
        {options.map(option => (
          <button type="button" key={option.value} role="option" data-value={option.value} tabIndex={-1}
            aria-selected={option.value === value} aria-disabled={option.disabled || undefined}
            {...help(option.description)} onClick={() => choose(option)}
            className="flex w-full items-center justify-between gap-2 rounded-md px-2 py-2 text-left text-sm hover:bg-surface-hover focus:bg-surface-hover focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-brand-500 aria-disabled:opacity-60">
            <span className="min-w-0 break-words">{option.label}</span>
            {option.value === value && <Check size={15} className="shrink-0 text-brand-500" aria-hidden="true" />}
          </button>
        ))}
      </div>
    </div>
  )
}
