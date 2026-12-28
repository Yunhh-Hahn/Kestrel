# Kestrel Design Notes

Neutral monochrome photo studio layout. Photos carry the color, chrome stays gray (dark default) or white (light).

## Color tokens

### Dark (`[data-theme="dark"]`, default)

| Token | Value | Usage |
| :--- | :--- | :--- |
| `--bg-canvas` | `#141416` | Main photo grid (`#000000` in lightbox) |
| `--bg-surface` | `#1C1C1E` | Top bar, left sidebar, panels |
| `--bg-elevated` | `#262629` | Inputs, hover surfaces, drawers, dialogs |
| `--border-subtle` | `#2C2C2E` | Hairline dividers |
| `--border-strong` | `#3A3A3C` | Input and button borders |
| `--text-primary` | `#F5F5F7` | Primary labels, headings, filenames |
| `--text-secondary` | `#98989F` | Metadata, `Review` counts |
| `--primary-fill` | `#F5F5F7` | Primary button fill |
| `--primary-hover` | `#E5E5EA` | Primary button hover |
| `--primary-ink` | `#111112` | Text on `--primary-fill` |
| `--accent` | `#0A84FF` | Selection ring and focus outline |
| `--accent-hover` | `#409CFF` | Accent hover |
| `--accent-ink` | `#FFFFFF` | Text on accent |
| `--triage-approve` | `#30D158` | `Ready` counts and keep actions |
| `--triage-review` | `#98989F` | Neutral secondary text |
| `--triage-reject` | `#FF453A` | Reject actions |

### Light (`[data-theme="light"]`)

| Token | Value | Usage |
| :--- | :--- | :--- |
| `--bg-canvas` | `#FFFFFF` | Main photo grid |
| `--bg-surface` | `#F5F5F7` | Top bar, left sidebar, panels |
| `--bg-elevated` | `#EBEBF0` | Inputs, hover surfaces, drawers, dialogs |
| `--border-subtle` | `#E5E5EA` | Hairline dividers |
| `--border-strong` | `#D1D1D6` | Input and button borders |
| `--text-primary` | `#1D1D1F` | Primary text |
| `--text-secondary` | `#6E6E73` | Secondary text |
| `--primary-fill` | `#18181B` | Primary button fill |
| `--primary-hover` | `#27272A` | Primary button hover |
| `--primary-ink` | `#FFFFFF` | Text on `--primary-fill` |
| `--accent` | `#0071E3` | Selection ring and focus outline |
| `--accent-hover` | `#0077ED` | Accent hover |
| `--accent-ink` | `#FFFFFF` | Text on accent |
| `--triage-approve` | `#16A34A` | `Ready` counts and keep actions |
| `--triage-review` | `#6E6E73` | Neutral secondary text |
| `--triage-reject` | `#DC2626` | Reject actions |

## Typography and motion

- System font stacks (no webfont downloads):
  - `--font-sans`: `-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'SF Pro Display', system-ui, sans-serif`
  - `--font-mono`: `ui-monospace, 'SF Mono', Menlo, monospace`
- Scale: `--text-lg: 18px`, `--text-md: 14px`, `--text-sm: 13px`. Use `font-variant-numeric: tabular-nums` on counts, scores, and timers.
- Keep icons minimal (arrows, close, info, theme, upload, zoom).
- No animation on keyboard triage. Subtle press feedback (`scale(0.97)`, `100ms ease-out`), explicit transition properties (`150ms cubic-bezier(0.23, 1, 0.32, 1)`), and respect `prefers-reduced-motion: reduce`.

## Review Studio

- Left rail (`Vendors`): lists vendors with photos (`Vendor`, `Ready`, `Review`). Empty vendors sit in a collapsed `No photos (N)` group at the bottom. Includes an `All vendors` toggle.
- Three tabs above the grid: `To review (N)`, `Ready (N)`, and `Rejected (N)`.
- Photo grid runs full width (`2` to `6` columns via slider, default `3`).
- Slide-over `Info` drawer (`I`, closed by default): filename, status, match reason, vendor reassignment dropdown, burst stack strip, and collapsed `Technical details`.
- Lightbox: `#000000` background, circular `<` and `>` arrows, click-to-zoom (`1x` / `2.2x`), wheel and `+`/`-`/`0` zoom (`1x` to `4x`), drag-to-pan when zoomed.

## Keyboard shortcuts

- `Space` / `Enter`: open or close lightbox (`Esc` closes)
- `ArrowLeft` / `ArrowRight` (`ArrowUp` / `ArrowDown` in grid): move between photos
- `K`: keep or restore
- `R`: reject
- `I`: toggle Info drawer
- `+` / `-` / `0`: zoom in lightbox
