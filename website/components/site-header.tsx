import Link from "next/link";
import { GithubIcon } from "./github-icon";

import { site } from "@/lib/site";
import { Logo } from "./logo";

const links = [
    { href: "/#features", label: "Features" },
    { href: "/#code", label: "Code" },
    { href: "/docs/", label: "Docs" },
    { href: "/docs/rest-api/", label: "REST API" },
];

export function SiteHeader() {
    return (
        <header className="sticky top-0 z-40 border-b-2 border-ink bg-paper/85 backdrop-blur-xl">
            <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5">
                <Link href="/" aria-label="Quiver home">
                    <Logo />
                </Link>
                <nav className="flex items-center gap-1 text-sm text-ink-soft">
                    {links.map((l) => (
                        <Link
                            key={l.href}
                            href={l.href}
                            className="hidden rounded-lg px-3 py-2 transition hover:bg-sand hover:text-ink sm:block font-medium"
                        >
                            {l.label}
                        </Link>
                    ))}
                    <a
                        href={site.repo}
                        className="ml-2 flex items-center gap-2 rounded-lg border-2 border-ink bg-card px-3 py-2 font-medium text-ink shadow-block-sm transition hover:-translate-y-px"
                    >
                        <GithubIcon />
                        <span className="hidden sm:inline">GitHub</span>
                    </a>
                </nav>
            </div>
        </header>
    );
}
