# Kestrel: Design System (`DESIGN.md`)

Grounded in **Apple Photos (macOS HIG)**, **Google Photos web lightbox**, **shadcn/ui neutral monochrome**, and `apple-design` / `emil-design-eng` craft principles.

## 1. Aesthetic Direction: Calm Monochrome Photo Studio

- **Zero AI-slop defaults:** No neon cyan/teal accents, no glowing borders, no amber warning-colored review chores, no identical card-in-card cages, no decorative icons stamped onto every heading.
- **Content first:** Photographs carry all the color. Surrounding chrome uses neutral macOS charcoal (dark mode) or clean paper white (light mode).
- **Direct product patterns:**
  - *Apple Photos (macOS HIG):* Layered neutral grays (`#141416`, `#1C1C1E`, `#262629`), system SF font stack, calm Apple green (`#30D158`) highlighting `Ready` counts, Apple blue (`#0A84FF`) reserved strictly for focus and selection rings.
  - *shadcn/ui Neutral Monochrome:* High-contrast monochrome primary buttons (`#F5F5F7` fill / `#111112` ink in dark; `#18181B` fill / `#FFFFFF` ink in light).
  - *Google Photos Web Lightbox:* Pure `#000000` full-screen canvas, large floating circular `<` and `>` arrows on the photo edges, click-to-zoom + 1:1 drag-to-pan, translucent top and bottom glass controls.

## 2. Color Tokens

### Dark Mode (`[data-theme="dark"]`, default)

| Token | Value | Usage |
| :--- | :--- | :--- |
| `--bg-canvas` | `#141416` | Main photo grid canvas (`#000000` inside Lightbox) |
| `--bg-surface` | `#1C1C1E` | Top bar, left sidebar, panels |
| `--bg-elevated` | `#262629` | Inputs, hover surfaces, drawers, dialogs |
| `--border-subtle` | `#2C2C2E` | Hairline dividers |
| `--border-strong` | `#3A3A3C` | Input and button borders |
| `--text-primary` | `#F5F5F7` | Primary labels, headings, filenames |
| `--text-secondary` | `#98989F` | Secondary metadata, calm `Review` counts |
| `--primary-fill` | `#F5F5F7` | Monochrome primary CTA button |
| `--primary-hover` | `#E5E5EA` | Primary CTA hover |
| `--primary-ink` | `#111112` | High-contrast text on `--primary-fill` |
| `--accent` | `#0A84FF` | Selection ring and keyboard focus outline only |
| `--accent-hover` | `#409CFF` | Accent hover |
| `--accent-ink` | `#FFFFFF` | Text on accent |
| `--triage-approve` | `#30D158` | `Ready` counts and Keep/Approve actions |
| `--triage-review` | `#98989F` | Calm neutral secondary (never anxious amber) |
| `--triage-reject` | `#FF453A` | Destructive/Reject actions |

### Light Mode (`[data-theme="light"]`)

| Token | Value | Usage |
| :--- | :--- | :--- |
| `--bg-canvas` | `#FFFFFF` | Main photo grid canvas |
| `--bg-surface` | `#F5F5F7` | Top bar, left sidebar, panels |
| `--bg-elevated` | `#EBEBF0` | Inputs, hover surfaces, drawers, dialogs |
| `--border-subtle` | `#E5E5EA` | Hairline dividers |
| `--border-strong` | `#D1D1D6` | Input and button borders |
| `--text-primary` | `#1D1D1F` | Primary text |
| `--text-secondary` | `#6E6E73` | Secondary text |
| `--primary-fill` | `#18181B` | Monochrome primary CTA button |
| `--primary-hover` | `#27272A` | Primary CTA hover |
| `--primary-ink` | `#FFFFFF` | Text on `--primary-fill` |
| `--accent` | `#0071E3` | Selection ring and focus outline only |
| `--accent-hover` | `#0077ED` | Accent hover |
| `--accent-ink` | `#FFFFFF` | Text on accent |
| `--triage-approve` | `#16A34A` | `Ready` counts and Keep/Approve actions |
| `--triage-review` | `#6E6E73` | Calm neutral secondary |
| `--triage-reject` | `#DC2626` | Destructive/Reject actions |

## 3. Typography & Craft Rules

- **Native macOS font stacks** (0ms load, zero blocked external requests):
  - `--font-sans`: `-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'SF Pro Display', system-ui, sans-serif`
  - `--font-mono`: `ui-monospace, 'SF Mono', Menlo, monospace` (paths, JSON preview, logs, `<kbd>`)
- **Size scale:** `--text-lg: 18px`, `--text-md: 14px`, `--text-sm: 13px` (never smaller than `13px`). `font-variant-numeric: tabular-nums` on counts, scores, and timers.
- **Icon restraint:** Do not place icons next to every section heading or text-only button. Use Lucide icons only where they carry clear meaning (arrows, close, info, theme, upload, zoom).
- **Motion:** Zero animation on high-frequency keyboard triage. Subtle press feedback (`:active { transform: scale(0.97) }`, `100ms ease-out`). Explicit transition properties (`150ms cubic-bezier(0.23, 1, 0.32, 1)`), never `transition: all`. Honor `@media (prefers-reduced-motion: reduce)`.

## 4. Review Studio UX (Simple & Calm)

- **Left rail (`Vendors`):**
  - Shows only vendors with photos (`ready + review > 0`). Columns: `Vendor` | `Ready` (Apple green when `> 0`) | `Review` (calm muted gray).
  - Empty `0 / 0` vendors tuck into a collapsed `No photos (N)` section at the bottom.
  - Defaults to the first vendor with photos (prefers `review > 0`, else `ready > 0`). Includes a subtle `All vendors` toggle in the header.
- **3 Clear Tabs above the grid:**
  - `To review (N)`
  - `Ready (N)` (combines auto-matched and manually kept photos — users do not need to learn the difference)
  - `Rejected (N)`
- **No permanent right sidebar:** Full width goes to the photo grid (`2` to `6` columns via a clean size slider, defaulting to **`3`** large skimming photos per row).
- **Inline photo actions (hover/focus/selected):** `Keep` and `Reject` in `To review`; `Reject` in `Ready`; `Restore` in `Rejected`. Never a confusing `"Needs review"` action button during triage.
- **Slide-over `Info` drawer (`i` button, closed by default):** Filename, plain status, 1-sentence reason why it matched, vendor reassign dropdown, Keep/Reject, burst stack strip, and collapsed `Technical details`.
- **Google Photos Lightbox (`Space` / `Enter` toggle, `Esc` close):**
  - Pure `#000000` canvas, floating circular `<` and `>` arrows on the photo edges.
  - Click-to-zoom (`1x` <-> `2.2x`), wheel / `+` / `-` / `0` zoom (`1x` to `4x`), 1:1 Pointer Events drag-to-pan when zoomed.
  - Floating bottom dark-glass pill with `Keep (A)` and `Reject (⌫)` (or `Restore (A)`).
- **Human Keyboard Shortcuts:**
  - `Space` / `Enter`: open or close Lightbox (`Esc` also closes)
  - `ArrowLeft` / `ArrowRight` (and `ArrowUp` / `ArrowDown` in grid): step photos
  - `A` or `K`: Keep / Restore
  - `Backspace` / `Delete`: Reject
  - `I`: toggle Info drawer
  - `+` / `-` / `0`: zoom controls in Lightbox
