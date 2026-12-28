import { useRef, useState } from 'react';
import { X } from 'lucide-react';
import { key, mergeTagValues } from '../vendorRows';

interface TagInputProps {
  id?: string;
  values: string[];
  onChange: (values: string[]) => void;
  placeholder?: string;
  ariaLabel?: string;
  ariaDescribedBy?: string;
  title?: string;
  disabled?: boolean;
}

export function TagInput({
  id, values, onChange, placeholder, ariaLabel, ariaDescribedBy, title, disabled,
}: TagInputProps) {
  const [draft, setDraft] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  function commit(raw: string) {
    const next = mergeTagValues(values, raw);
    if (next.length !== values.length) onChange(next);
    setDraft('');
  }

  return (
    <div
      className="tag-input"
      title={title}
      data-disabled={disabled ? 'true' : undefined}
      onClick={(e) => {
        if (disabled || (e.target instanceof Element && e.target.closest('button'))) return;
        inputRef.current?.focus();
      }}
    >
      {values.map((item, i) => (
        <span key={`${key(item)}-${i}`} className="tag-chip">
          <span className="tag-chip-label">{item}</span>
          <button
            type="button"
            disabled={disabled}
            aria-label={'Remove ' + item}
            onClick={() => {
              onChange(values.filter((_, idx) => idx !== i));
              inputRef.current?.focus();
            }}
          >
            <X size={12} aria-hidden="true" />
          </button>
        </span>
      ))}
      <input
        ref={inputRef}
        id={id}
        type="text"
        className="tag-input-field"
        value={draft}
        disabled={disabled}
        autoComplete="off"
        placeholder={values.length === 0 ? placeholder : ''}
        aria-label={ariaLabel}
        aria-describedby={ariaDescribedBy}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === 'Enter' || e.key === ',') {
            e.preventDefault();
            if (draft.trim()) commit(draft);
          } else if (e.key === 'Backspace' && !draft && values.length > 0) {
            e.preventDefault();
            onChange(values.slice(0, -1));
          }
        }}
        onPaste={(e) => {
          const text = e.clipboardData.getData('text');
          if (!/[\r\n,;]/.test(text)) return;
          e.preventDefault();
          commit(draft ? `${draft}\n${text}` : text);
        }}
        onBlur={() => {
          if (draft.trim()) commit(draft);
        }}
      />
    </div>
  );
}
