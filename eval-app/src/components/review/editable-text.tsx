"use client";

import { useEffect, useLayoutEffect, useRef } from "react";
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

  // Layout effect, not a plain effect: measuring before paint avoids a
  // visible flash at the wrong height.
  useLayoutEffect(resize, [value]);

  // A width-dependent measurement taken once on mount can be wrong if the
  // surrounding grid/flex layout hasn't reached its final column width yet
  // (e.g. this card mounts before the review workspace's grid settles) --
  // that wrong height then never self-corrects since nothing re-triggers it.
  // Re-measure whenever this textarea's own width actually changes; ignore
  // notifications caused by our own height writes above.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let lastWidth = el.getBoundingClientRect().width;
    const observer = new ResizeObserver(([entry]) => {
      const width = entry.contentRect.width;
      if (Math.abs(width - lastWidth) > 0.5) {
        lastWidth = width;
        resize();
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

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
