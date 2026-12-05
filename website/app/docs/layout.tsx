import { DocsPager, DocsSidebar } from "@/components/docs-nav";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

export default function DocsLayout({ children }: { children: React.ReactNode }) {
  return (
    <>
      <SiteHeader />
      <div className="mx-auto grid max-w-7xl gap-10 px-5 lg:grid-cols-[15rem_1fr]">
        <aside className="hidden lg:block">
          <div className="sticky top-16 max-h-[calc(100vh-4rem)] overflow-y-auto py-10">
            <DocsSidebar />
          </div>
        </aside>
        <main className="min-w-0 py-10 lg:py-14">
          <details className="mb-8 rounded-xl border-2 border-ink bg-card p-4 shadow-block-sm lg:hidden">
            <summary className="cursor-pointer text-sm font-medium text-ink-soft">Documentation menu</summary>
            <div className="mt-4">
              <DocsSidebar />
            </div>
          </details>
          <article className="prose prose-invert max-w-3xl prose-headings:tracking-tight prose-h1:text-4xl prose-h1:font-extrabold prose-headings:font-bold prose-a:text-rust prose-a:font-medium prose-a:underline-offset-4 prose-a:no-underline hover:prose-a:underline prose-strong:text-ink prose-th:text-ink prose-td:text-ink-soft">
            {children}
          </article>
          <div className="max-w-3xl">
            <DocsPager />
          </div>
        </main>
      </div>
      <SiteFooter />
    </>
  );
}
