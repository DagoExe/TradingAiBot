import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import type { TooltipContentProps } from "recharts";
import type { NameType, ValueType } from "recharts/types/component/DefaultTooltipContent";
import { allocationSlices } from "../lib/charts.ts";
import type { Slice } from "../lib/charts.ts";
import { money, pct } from "../lib/format.ts";
import type { Position } from "../lib/types.ts";

/**
 * How the capital is split: one slice per large holding, the rest folded
 * into "Altri", and cash. The ring carries the shape; the legend beside it
 * carries every number in text, so nothing is read off a colour alone.
 */
export function AllocationDonut({ positions, cash, investedShare }: {
  positions: Position[]; cash: number; investedShare: number;
}) {
  const slices = allocationSlices(positions, cash);
  if (!slices.length) return <p className="py-6 text-center text-sm text-dim">Nessun capitale da mostrare.</p>;

  return (
    <div className="flex items-center gap-5">
      <div className="relative h-36 w-36 shrink-0 sm:h-40 sm:w-40">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={slices}
              dataKey="value"
              nameKey="label"
              innerRadius="72%"
              outerRadius="100%"
              startAngle={90}
              endAngle={-270}
              // The 2px gap between slices is the card's own colour, so
              // neighbouring hues never touch.
              stroke="var(--color-surface)"
              strokeWidth={2}
              cornerRadius={3}
              animationDuration={500}
            >
              {slices.map((s) => <Cell key={s.key} fill={s.color} />)}
            </Pie>
            <Tooltip content={(p) => <SliceTip {...p} />} isAnimationActive={false} />
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-xl font-semibold leading-none">{pct(investedShare, 0)}</span>
          <span className="mt-1 text-[11px] text-dim">investito</span>
        </div>
      </div>

      <ul className="min-w-0 flex-1 space-y-1.5 text-[13px]">
        {slices.map((s) => (
          <li key={s.key} className="flex items-center gap-2">
            <i className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: s.color }} aria-hidden="true" />
            <span className="min-w-0 flex-1 truncate" title={s.members?.join(", ")}>{s.label}</span>
            <span className="text-dim">{pct(s.share, 0)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function SliceTip({ active, payload }: TooltipContentProps<ValueType, NameType>) {
  const s = active ? (payload?.[0]?.payload as Slice | undefined) : undefined;
  if (!s) return null;
  return (
    <div className="rounded-lg bg-raised px-3 py-2 text-xs shadow-lg ring-1 ring-line">
      <div className="font-medium text-fg">{s.label}</div>
      <div className="mt-0.5 text-dim">{money(s.value)} · {pct(s.share, 1)}</div>
      {s.members && <div className="mt-0.5 max-w-48 text-faint">{s.members.join(", ")}</div>}
    </div>
  );
}
