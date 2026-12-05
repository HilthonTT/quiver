import { Info, TriangleAlert } from "lucide-react";

export function Callout({
    type = "info",
    children,
}: {
    type?: "info" | "warn";
    children: React.ReactNode;
}) {
    const warn = type === "warn";
    const Icon = warn ? TriangleAlert : Info;
    return (
        <div
            className={`not-prose my-6 flex gap-3 rounded-xl border-2 p-4 text-sm leading-relaxed ${
                warn
                    ? "border-warning bg-warning/10 text-ink"
                    : "border-ink bg-card text-ink"
            }`}
        >
            <Icon
                className={`mt-0.5 size-4 shrink-0 ${warn ? "text-warning" : "text-rust"}`}
            />
            <div className="[&_code]:rounded [&_code]:bg-sand [&_code]:px-1 [&_code]:font-mono">
                {children}
            </div>
        </div>
    );
}

export function Kbd({ children }: { children: React.ReactNode }) {
    return (
        <kbd className="rounded-md border border-faded border-b-2 border-b-stone bg-card px-1.5 py-0.5 font-mono text-[0.8em] text-ink">
            {children}
        </kbd>
    );
}
