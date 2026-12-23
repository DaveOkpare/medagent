"use client";

import { useRef, useState, type PointerEvent, type WheelEvent } from "react";

export interface Viewport {
  x: number;
  y: number;
  scale: number;
}

const MIN_SCALE = 0.15;
const MAX_SCALE = 2.5;
export const ZOOM_STEP = 1.25;

interface DragStart {
  pointerX: number;
  pointerY: number;
  originX: number;
  originY: number;
}

/**
 * Pan and zoom for an SVG whose `viewBox` is `viewWidth` units wide: drag to pan,
 * wheel or buttons to zoom. Spread `handlers` onto the `<svg>`.
 */
export function useViewport(initial: Viewport, viewWidth: number) {
  const [view, setView] = useState<Viewport>(initial);
  const drag = useRef<DragStart | null>(null);

  const zoom = (factor: number) => setView((v) => ({ ...v, scale: Math.min(MAX_SCALE, Math.max(MIN_SCALE, v.scale * factor)) }));
  const stop = () => {
    drag.current = null;
  };

  const handlers = {
    onPointerDown: (e: PointerEvent<SVGSVGElement>) => {
      drag.current = { pointerX: e.clientX, pointerY: e.clientY, originX: view.x, originY: view.y };
    },
    onPointerMove: (e: PointerEvent<SVGSVGElement>) => {
      const start = drag.current;
      if (!start) return;
      const unitsPerPixel = viewWidth / e.currentTarget.getBoundingClientRect().width;
      setView((v) => ({ ...v, x: start.originX + (e.clientX - start.pointerX) * unitsPerPixel, y: start.originY + (e.clientY - start.pointerY) * unitsPerPixel }));
    },
    onPointerUp: stop,
    onPointerLeave: stop,
    onWheel: (e: WheelEvent<SVGSVGElement>) => zoom(e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP),
  };

  return { view, setView, zoomIn: () => zoom(ZOOM_STEP), zoomOut: () => zoom(1 / ZOOM_STEP), handlers };
}
