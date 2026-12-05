"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

export function CopyCommand({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="group flex w-full max-w-3xl items-center gap-3 rounded-xl border-2 border-ink bg-ink py-2 pr-2 pl-4 font-mono text-[0.8rem] shadow-[4px_4px_0_0_var(--color-rust)] sm:text-sm">
      <span className="select-none text-rust-light">$</span>
      <code className="flex-1 overflow-x-auto whitespace-nowrap text-left text-paper [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        {command}
      </code>
      <button
        type="button"
        aria-label="Copy command"
        onClick={async () => {
          await navigator.clipboard.writeText(command);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        }}
        className="rounded-lg p-2 text-faded transition hover:bg-paper/10 hover:text-paper"
      >
        {copied ? (
          <Check className="size-4 text-rust-light" />
        ) : (
          <Copy className="size-4" />
        )}
      </button>
    </div>
  );
}
