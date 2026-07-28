"use client";

import { useEffect, useRef } from "react";
import clsx from "clsx";

/**
 * A textarea that reads like plain text until focused and grows with its
 * content — so the transcript stays calm but every part is directly editable.
 */
export function EditableText({
  value,
  onChange,
  placeholder,
  className,
  monospace,
  ariaLabel,
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  className?: string;
  monospace?: boolean;
  ariaLabel?: string;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);

  function resize() {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }

  useEffect(resize, [value]);

  return (
    <textarea
      ref={ref}
      value={value}
      aria-label={ariaLabel}
      placeholder={placeholder}
      onChange={(e) => onChange(e.target.value)}
      onInput={resize}
      rows={1}
      className={clsx(
        "editable block w-full resize-none border-0 bg-transparent p-0 leading-relaxed text-ink outline-none placeholder:text-ink-faint focus:ring-0",
        monospace && "font-mono text-[13px]",
        className,
      )}
    />
  );
}
