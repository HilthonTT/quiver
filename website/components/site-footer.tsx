import Link from "next/link";

import { site } from "@/lib/site";
import { Logo } from "./logo";

export function SiteFooter() {
    return (
        <footer className="border-t-2 border-ink">
            <div className="mx-auto flex max-w-7xl flex-col gap-6 px-5 py-10 text-sm text-stone sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-center gap-4">
                    <Logo />
                    <span>MIT licensed · written from scratch in Rust</span>
                </div>
                <div className="flex gap-6">
                    <Link href="/docs/" className="hover:text-ink">
                        Docs
                    </Link>
                    <Link href="/docs/rest-api/" className="hover:text-ink">
                        REST API
                    </Link>
                    <a href={site.repo} className="hover:text-ink">
                        GitHub
                    </a>
                    <a
                        href={`${site.repo}/issues`}
                        className="hover:text-ink"
                    >
                        Issues
                    </a>
                </div>
            </div>
        </footer>
    );
}
