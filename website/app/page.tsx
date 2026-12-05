import Link from "next/link";
import {
    Archive,
    ArrowRight,
    Boxes,
    Filter,
    HardDrive,
    KeyRound,
    Network,
    PencilLine,
    Ruler,
    SquareTerminal,
} from "lucide-react";

import { CopyCommand } from "@/components/copy-command";
import { GithubIcon } from "@/components/github-icon";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";
import { site } from "@/lib/site";

/** The banner's dot grid behind the hero, with a faint rust glow. */
function Backdrop() {
    return (
        <div
            aria-hidden
            className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[48rem] overflow-hidden"
        >
            <div className="bg-dots absolute inset-0" />
            <div className="absolute top-24 left-1/2 h-72 w-[60rem] -translate-x-1/2 rounded-[100%] bg-rust/10 blur-3xl" />
        </div>
    );
}

function Section({
    id,
    eyebrow,
    title,
    intro,
    children,
}: {
    id?: string;
    eyebrow: string;
    title: React.ReactNode;
    intro?: string;
    children: React.ReactNode;
}) {
    return (
        <section id={id} className="mx-auto max-w-7xl scroll-mt-24 px-5 py-24">
            <p className="font-mono text-xs uppercase tracking-[0.25em] font-semibold text-rust">
                {eyebrow}
            </p>
            <h2 className="mt-3 max-w-3xl text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">
                {title}
            </h2>
            {intro && (
                <p className="mt-4 max-w-2xl text-lg leading-relaxed text-ink-soft">
                    {intro}
                </p>
            )}
            <div className="mt-12">{children}</div>
        </section>
    );
}

/** A code sample; lines starting with a comment marker are dimmed. */
function Sample({
    title,
    lang,
    code,
}: {
    title: string;
    lang: string;
    code: string;
}) {
    return (
        <div className="flex min-w-0 flex-col overflow-hidden rounded-3xl border-2 border-ink bg-ink shadow-[4px_4px_0_0_var(--color-rust)]">
            <div className="flex items-center justify-between border-b border-paper/10 px-6 py-3">
                <span className="text-sm font-semibold text-paper">
                    {title}
                </span>
                <span className="font-mono text-xs text-faded">{lang}</span>
            </div>
            {/* The card keeps its padding; only the inner area scrolls, so the scrollbar stays off the rounded edge. */}
            {/* The scroll area fills the rest of the card, so every card's scrollbar sits at the same height. */}
            <div className="relative flex min-h-0 min-w-0 flex-1 flex-col px-6 pt-5 pb-4">
                <div className="min-h-0 min-w-0 flex-1 overflow-x-auto pb-2 scroll-on-ink">
                    <pre className="w-max min-w-full font-mono text-[0.8rem] leading-6 text-line">
                        <code>
                            {code.split("\n").map((line, i) => {
                                const comment = /^\s*(#|\/\/)/.test(line);
                                return (
                                    <span
                                        key={i}
                                        className={
                                            comment
                                                ? "text-faded"
                                                : undefined
                                        }
                                    >
                                        {line}
                                        {"\n"}
                                    </span>
                                );
                            })}
                        </code>
                    </pre>
                </div>
                {/* A soft fade on the right edge, the full height of the code but clear of the scrollbar. */}
                <div
                    aria-hidden
                    className="pointer-events-none absolute top-5 right-6 bottom-[calc(1rem+10px)] w-10 bg-gradient-to-l from-ink to-transparent"
                />
            </div>
        </div>
    );
}

const features = [
    {
        icon: Network,
        title: "Three indexes",
        text: "HNSW for large collections, exact flat search, and a k-d tree for exact search in low dimensions.",
    },
    {
        icon: Ruler,
        title: "Five metrics",
        text: "Cosine, Euclidean, dot product, Manhattan and Hamming. Distances are always lower = closer.",
    },
    {
        icon: Filter,
        title: "Filtered search",
        text: "MongoDB-style metadata filters ($gte, $in, $or, nested fields), applied during the index traversal.",
    },
    {
        icon: PencilLine,
        title: "Data operations",
        text: "Merge or replace metadata, count and delete by filter, search by id, recommend, distance thresholds.",
    },
    {
        icon: HardDrive,
        title: "Durable storage",
        text: "A checksummed write-ahead log with checkpoints by default, RocksDB behind a feature flag, or memory.",
    },
    {
        icon: Archive,
        title: "Snapshots",
        text: "SHA-256-verified .tar.gz backups you can download, upload and restore, with retention and a schedule.",
    },
    {
        icon: KeyRound,
        title: "API keys",
        text: "REST and gRPC behind read-only and read-write keys, compared in constant time.",
    },
    {
        icon: Boxes,
        title: "Embeddable",
        text: "Run it as a server, or link the quiver-db crate and keep everything in-process.",
    },
];

const python = `# pip install ./clients/python
from quiver import Client

client = Client("http://localhost:6900")
books = client.get_or_create_collection("books", dimension=3)
books.upsert([
    ("dune", [0.9, 0.1, 0.0], {"year": 1965}),
    ("hobbit", [0.1, 0.9, 0.2], {"year": 1937}),
])
for hit in books.search([1.0, 0.0, 0.0], k=1, filter={"year": {"$gt": 1950}}):
    print(hit.id, hit.distance)  # dune 0.006116271018981934`;

const curl = `# create a collection, add a point, search
curl -X POST localhost:6900/collections \\
  -H 'content-type: application/json' \\
  -d '{"name": "places", "dimension": 2, "metric": "euclidean"}'

curl -X POST localhost:6900/collections/places/points \\
  -H 'content-type: application/json' \\
  -d '{"points": [{"id": "brussels", "vector": [4.35, 50.85]}]}'

curl -X POST localhost:6900/collections/places/search \\
  -H 'content-type: application/json' \\
  -d '{"vector": [5.5, 50.5], "k": 1}'`;

const rust = `// cargo add quiver-db --git https://github.com/HilthonTT/quiver
use quiver_db::{CollectionConfig, Database, Point};
use serde_json::json;

let db = Database::open("./quiver-data")?;
let books = db.create_collection("books", CollectionConfig::new(3))?;
books.upsert([
    Point::new("dune", vec![0.9, 0.1, 0.0])
        .with_metadata(json!({"year": 1965})),
])?;
for hit in books.search(&[1.0, 0.0, 0.0], 1)? {
    println!("{} {}", hit.id, hit.distance);
}`;

export default function Home() {
    return (
        <>
            <SiteHeader />
            <main className="relative isolate">
                <Backdrop />

                {/* Hero */}
                <section className="mx-auto max-w-7xl px-5 pt-20 pb-16 text-center sm:pt-28">
                    <Link
                        href="/docs/"
                        className="inline-flex items-center gap-2 rounded-full border-2 border-ink bg-card px-4 py-1.5 text-xs font-medium text-ink-soft shadow-block-sm transition hover:-translate-y-px hover:text-ink"
                    >
                        <span className="size-1.5 rounded-full bg-rust" />
                        Pre-1.0 · MIT licensed · Rust 1.89+
                        <ArrowRight className="size-3" />
                    </Link>
                    <h1 className="mx-auto mt-8 max-w-4xl text-6xl font-extrabold tracking-tight text-ink sm:text-8xl">
                        Quiver<span className="text-rust">.</span>
                    </h1>
                    <p className="mx-auto mt-5 max-w-3xl text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
                        {site.tagline}.
                    </p>
                    <p className="mx-auto mt-6 max-w-2xl text-lg leading-relaxed text-ink-soft">
                        Store vectors with JSON metadata, find their nearest
                        neighbours with HNSW, exact or k-d tree search, and
                        filter as you go. Run it as a server with REST and gRPC,
                        or embed it in your Rust program.
                    </p>
                    <div className="mt-10 flex flex-col items-center gap-4">
                        <CopyCommand command={site.install} />
                        <div className="flex flex-wrap justify-center gap-3">
                            <Link
                                href="/docs/quick-start/"
                                className="inline-flex items-center gap-2 rounded-xl border-2 border-ink bg-rust px-5 py-2.5 text-sm font-semibold text-card shadow-block transition hover:-translate-y-0.5 hover:shadow-[6px_6px_0_0_var(--color-ink)] active:translate-y-0 active:shadow-block-sm"
                            >
                                Get started <ArrowRight className="size-4" />
                            </Link>
                            <a
                                href={site.repo}
                                className="inline-flex items-center gap-2 rounded-xl border-2 border-ink bg-card px-5 py-2.5 text-sm font-semibold text-ink shadow-block transition hover:-translate-y-0.5 hover:shadow-[6px_6px_0_0_var(--color-ink)] active:translate-y-0 active:shadow-block-sm"
                            >
                                <GithubIcon /> Star on GitHub
                            </a>
                        </div>
                    </div>
                </section>

                {/* Features */}
                <Section
                    id="features"
                    eyebrow="Features"
                    title={
                        <>
                            A whole vector database,{" "}
                            <span className="text-rust">
                                no dependencies to run
                            </span>
                            .
                        </>
                    }
                    intro="One binary serves REST on port 6900 and gRPC on 6901. Collections, indexes, the write-ahead log and the snapshot archives are all Quiver's own code."
                >
                    <div className="grid gap-px overflow-hidden rounded-3xl border-2 border-ink bg-ink shadow-block sm:grid-cols-2 lg:grid-cols-4">
                        {features.map(({ icon: Icon, title, text }) => (
                            <div key={title} className="bg-card p-7">
                                <span className="inline-flex rounded-lg border-2 border-ink bg-paper p-2 text-rust">
                                    <Icon className="size-4" />
                                </span>
                                <h3 className="mt-4 font-semibold text-ink">
                                    {title}
                                </h3>
                                <p className="mt-1.5 text-sm leading-relaxed text-ink-soft">
                                    {text}
                                </p>
                            </div>
                        ))}
                    </div>
                    <div className="mt-5 grid gap-5 sm:grid-cols-2">
                        <Link
                            href="/docs/python/"
                            className="group flex items-center gap-4 rounded-3xl border-2 border-ink bg-card p-7 shadow-block transition hover:-translate-y-0.5 hover:shadow-[6px_6px_0_0_var(--color-ink)]"
                        >
                            <span className="inline-flex rounded-xl border-2 border-ink bg-paper p-2.5 text-rust">
                                <Boxes className="size-5" />
                            </span>
                            <span>
                                <span className="block font-semibold text-ink">
                                    Python and Rust clients
                                </span>
                                <span className="mt-1 block text-sm text-ink-soft">
                                    Typed sync and async Python with numpy
                                    support, and an async Rust client.
                                </span>
                            </span>
                        </Link>
                        <Link
                            href="/docs/tui/"
                            className="group flex items-center gap-4 rounded-3xl border-2 border-ink bg-card p-7 shadow-block transition hover:-translate-y-0.5 hover:shadow-[6px_6px_0_0_var(--color-ink)]"
                        >
                            <span className="inline-flex rounded-xl border-2 border-ink bg-paper p-2.5 text-rust">
                                <SquareTerminal className="size-5" />
                            </span>
                            <span>
                                <span className="block font-semibold text-ink">
                                    A terminal UI
                                </span>
                                <span className="mt-1 block text-sm text-ink-soft">
                                    Browse collections, insert, search and
                                    manage snapshots, with optional text
                                    embeddings.
                                </span>
                            </span>
                        </Link>
                    </div>
                </Section>

                {/* Code */}
                <Section
                    id="code"
                    eyebrow="In code"
                    title="From Python, from curl, or in-process."
                    intro="The same collection, three ways in. Every client speaks the same JSON filters and returns the same lower-is-closer distances."
                >
                    <div className="grid gap-5 lg:grid-cols-3">
                        <Sample title="Python" lang="python" code={python} />
                        <Sample title="REST" lang="sh" code={curl} />
                        <Sample title="Embedded" lang="rust" code={rust} />
                    </div>
                    <Link
                        href="/docs/quick-start/"
                        className="mt-8 inline-flex items-center gap-2 font-semibold text-rust underline-offset-4 hover:underline"
                    >
                        Walk through the quick start{" "}
                        <ArrowRight className="size-4" />
                    </Link>
                </Section>

                {/* CTA */}
                <section className="mx-auto max-w-7xl px-5 pb-28">
                    <div className="relative overflow-hidden rounded-3xl border-2 border-ink bg-card px-8 py-16 shadow-block text-center">
                        <div
                            aria-hidden
                            className="bg-dots absolute inset-0 -z-0 opacity-70"
                        />
                        <h2 className="relative text-3xl font-extrabold tracking-tight text-ink sm:text-4xl">
                            Clone it, run it, search.
                        </h2>
                        <p className="relative mx-auto mt-4 max-w-xl text-ink-soft">
                            One command builds and starts the server with a
                            local data directory. The docs cover the rest, from
                            filters to snapshots to API keys.
                        </p>
                        <div className="relative mt-8 flex justify-center">
                            <CopyCommand command={site.install} />
                        </div>
                        <div className="relative mt-6 flex justify-center">
                            <Link
                                href="/docs/"
                                className="inline-flex items-center gap-2 rounded-xl border-2 border-ink bg-rust px-5 py-2.5 text-sm font-semibold text-card shadow-block transition hover:-translate-y-0.5 hover:shadow-[6px_6px_0_0_var(--color-ink)] active:translate-y-0 active:shadow-block-sm"
                            >
                                Read the docs <ArrowRight className="size-4" />
                            </Link>
                        </div>
                    </div>
                </section>
            </main>
            <SiteFooter />
        </>
    );
}
