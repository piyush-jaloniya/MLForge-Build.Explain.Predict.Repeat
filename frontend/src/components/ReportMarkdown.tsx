import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function ReportMarkdown({ markdown }: { markdown: string }) {
  return (
    <article aria-label="Generated experiment report"
      className="min-w-0 space-y-4 text-sm leading-relaxed text-foreground/85
        [&_h1]:text-2xl [&_h1]:font-bold [&_h1]:text-foreground
        [&_h2]:mt-8 [&_h2]:border-b [&_h2]:border-border [&_h2]:pb-2
        [&_h2]:text-lg [&_h2]:font-semibold [&_h2]:text-foreground
        [&_ul]:ml-5 [&_ul]:list-disc [&_ol]:ml-5 [&_ol]:list-decimal [&_li]:mb-1
        [&_strong]:font-semibold [&_code]:break-words [&_code]:rounded
        [&_code]:bg-surface-hover [&_code]:px-1 [&_a]:text-brand-600 [&_a]:underline">
      <Markdown
        skipHtml
        remarkPlugins={[remarkGfm]}
        components={{
          table: ({ children }) => (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left">{children}</table>
            </div>
          ),
          th: ({ children, style }) => (
            <th scope="col" style={style} className="border-b border-border bg-surface-hover px-3 py-2 font-semibold">
              {children}
            </th>
          ),
          td: ({ children, style }) => (
            <td style={style} className="border-b border-border px-3 py-2">{children}</td>
          ),
        }}
      >
        {markdown}
      </Markdown>
    </article>
  )
}
