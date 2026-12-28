import type { ExportLinkMode } from '../types';

interface LinkModeFieldProps {
  value: ExportLinkMode;
  disabled?: boolean;
  name?: string;
  className?: string;
  onChange: (mode: ExportLinkMode) => void;
}

export function LinkModeField({
  value, disabled = false, name = 'link_mode', className, onChange,
}: LinkModeFieldProps) {
  return (
    <fieldset disabled={disabled} className={className}>
      <legend>File export mode</legend>
      <label>
        <input
          type="radio"
          name={name}
          value="clone"
          checked={value === 'clone'}
          onChange={() => onChange('clone')}
        />
        Independent copies (APFS clone)
      </label>
      <label>
        <input
          type="radio"
          name={name}
          value="symlink"
          checked={value === 'symlink'}
          onChange={() => onChange('symlink')}
        />
        Links to originals (symlink)
      </label>
    </fieldset>
  );
}
