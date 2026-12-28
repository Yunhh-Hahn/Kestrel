import { useRef, useState } from 'react';
import { ChevronDown, ChevronRight, FolderOpen, Plus, Trash2, X } from 'lucide-react';
import { useReferenceDrag } from '../hooks/useReferenceDrag';
import { referenceExtensions } from '../referenceFiles';
import type { ReferenceKind } from '../types';
import {
  assetKey, assignVendor, isReferenceKind, isUnassigned, moveReference, removeReference, sourceKey,
  type ReferencePosition, type ReferenceTarget, type SponsorRow,
} from '../vendorRows';
import { LoupeDialog } from './LoupeDialog';
import { TagInput } from './TagInput';

const assetKindLabels: Record<ReferenceKind, string> = {
  logo: 'Logo',
  product: 'Product',
  booth: 'Booth',
  headshot: 'Headshot (review only)',
};

export const referenceTypes = {
  logo: {
    title: 'Logos',
    description: 'Add multiple logo variants so Kestrel can spot each vendor on signs, clothing and packaging.',
  },
  product: {
    title: 'Products & prizes',
    description: 'Use close-ups of food, packaging, swag or prizes so Kestrel can match the item even when the logo is hard to see.',
  },
  booth: {
    title: 'Booths',
    description: 'Show the whole booth or table, including signs and displays, so Kestrel can recognise the setup.',
  },
  headshot: {
    title: 'Headshots',
    description: 'Add clear photos of vendor representatives or speakers. Face-only matches stay in “To review”.',
  },
} as const;

export function ImageInput({ id, disabled, onFiles, folder = false }: {
  id: string;
  disabled: boolean;
  folder?: boolean;
  onFiles: (files: File[]) => void;
}) {
  return (
    <input
      id={id}
      type="file"
      ref={input => { if (input) input.webkitdirectory = folder; }}
      accept={referenceExtensions}
      multiple
      className="studio-sr"
      disabled={disabled}
      onChange={(e) => {
        if (e.target.files?.length) onFiles(Array.from(e.target.files));
        e.target.value = '';
      }}
    />
  );
}

const extraKinds = ['product', 'booth', 'headshot'] as const;

interface VendorTableProps {
  rows: SponsorRow[];
  named: SponsorRow[];
  upload: (files: File[], rowId: string, kind: ReferenceKind) => void;
  dropTarget: (rowId: string, kind?: ReferenceKind) => React.HTMLAttributes<HTMLElement>;
  uploadDisabled: boolean;
  onChange: (rows: SponsorRow[]) => void;
  onRemoveRow: (row: SponsorRow, index: number) => void;
}

export function VendorTable({
  rows, named, upload, dropTarget, uploadDisabled, onChange, onRemoveRow,
}: VendorTableProps) {
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const naming = useRef(false);
  const [preview, setPreview] = useState<ReferencePosition>();
  const [announcement, setAnnouncement] = useState('');
  const viewing = rows.find(row => row.id === preview?.rowId);
  const photo = viewing && preview && viewing.assets[preview.index];
  const drag = useReferenceDrag(rows, move);

  function move(from: ReferencePosition, to: ReferenceTarget) {
    const result = moveReference(rows, from, to);
    if (!result) return;
    const { target, position, asset, kindChanged } = result;
    onChange(result.rows);
    if (preview) setPreview(position);
    if (asset.kind !== 'logo' && !expanded.has(target.id)) toggle(target.id);
    const vendor = target.name.trim() || 'row ' + (rows.indexOf(target) + 1);
    setAnnouncement(`Moved ${asset.original_filename} to ${vendor}${kindChanged ? ` as ${assetKindLabels[asset.kind]}` : ''}.`);
  }

  function removeAsset(position: ReferencePosition) {
    const nextRows = removeReference(rows, position);
    onChange(nextRows);
    if (preview?.rowId !== position.rowId) return;
    const nextRow = nextRows.find(row => row.id === position.rowId);
    if (nextRow && nextRow.assets.length > 0) {
      setPreview({ rowId: position.rowId, index: Math.min(position.index, nextRow.assets.length - 1) });
    } else {
      setPreview(undefined);
    }
  }

  function removeVendor(row: SponsorRow, index: number) {
    if (preview?.rowId === row.id) setPreview(undefined);
    onRemoveRow(row, index);
  }

  function patch(row: SponsorRow, changes: Partial<SponsorRow>) {
    onChange(rows.map((item) => item.id === row.id ? { ...item, ...changes, pendingLogoMatch: false } : item));
  }

  function toggle(id: string) {
    setExpanded(current => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function thumbnail(row: SponsorRow, index: number, name: string) {
    const asset = row.assets[index];
    const label = assetKindLabels[asset.kind] + ' ' + asset.original_filename;
    const position = { rowId: row.id, index };
    return (
      <div key={assetKey(asset)} className="matrix-asset-item">
        <button type="button" className="matrix-thumbnail"
          title={label} aria-label={'View ' + label + ' for ' + name}
          aria-describedby={asset.kind === 'logo' ? 'reference-help' : row.id + asset.kind + '-help'}
          aria-haspopup="dialog" disabled={uploadDisabled}
          {...drag(position, () => setPreview(position))}>
          <img src={asset.preview_url} alt="" draggable={false} loading="lazy" width={36} height={36} />
        </button>
        <button type="button" className="matrix-delete" title={'Remove ' + asset.original_filename}
          aria-label={'Remove ' + label + ' from ' + name} disabled={uploadDisabled}
          onClick={() => removeAsset(position)}>
          <X size={12} aria-hidden="true" />
        </button>
      </div>
    );
  }

  function picker(row: SponsorRow, name: string, kind: ReferenceKind, folder = false) {
    const label = (folder ? 'Add a folder of ' : 'Add ') + referenceTypes[kind].title.toLowerCase() + ' for ' + name;
    const Icon = folder ? FolderOpen : Plus;
    return (
      <label className="matrix-add" title={label} aria-disabled={uploadDisabled}>
        <Icon size={16} aria-hidden="true" />
        <span className="studio-sr">{label}</span>
        <ImageInput id={row.id + kind + (folder ? '-folder' : '-files')}
          folder={folder} disabled={uploadDisabled} onFiles={files => upload(files, row.id, kind)} />
      </label>
    );
  }

  function images(row: SponsorRow, name: string, kind: ReferenceKind) {
    return (
      <div className="matrix-images matrix-gallery">
        {row.assets.map((asset, i) => asset.kind === kind && thumbnail(row, i, name))}
        <div className="matrix-pickers">
          {picker(row, name, kind)}
          {picker(row, name, kind, true)}
        </div>
      </div>
    );
  }

  function details(row: SponsorRow, name: string) {
    return (
      <tr className="matrix-details" id={row.id + '-references'}>
        <td colSpan={6}>
          {extraKinds.map(kind => {
            const { title, description } = referenceTypes[kind];
            return (
              <div className="matrix-group" key={kind} role="group" aria-label={title + ' for ' + name}
                data-vendor-id={row.id} data-reference-kind={kind}
                {...dropTarget(row.id, kind)}>
                <div className="matrix-guidance">
                  <strong>{title}</strong>
                  <p className="studio-hint" id={row.id + kind + '-help'}>{description}</p>
                  {kind === 'product' && (
                    <div className="matrix-products">
                      <label htmlFor={row.id + 'products'}>Item names</label>
                      <TagInput
                        id={row.id + 'products'}
                        values={row.products}
                        placeholder="kraft poke bowl, black and gold VIP card"
                        ariaLabel={'Item names for ' + name}
                        ariaDescribedBy={row.id + 'products-help'}
                        onChange={products => patch(row, { products })}
                      />
                      <span className="studio-hint" id={row.id + 'products-help'}>
                        Press Enter after each multi-word item description. Avoid single generic words like “VIP” because they also trigger OCR.
                      </span>
                    </div>
                  )}
                </div>
                {images(row, name, kind)}
              </div>
            );
          })}
        </td>
      </tr>
    );
  }

  return (
    <div className="sponsor-matrix">
      <p className="studio-hint" id="reference-help">
        {rows.some(isUnassigned) && 'Press Tab to name the next vendor. '}
        Drop variants on the same row. Expand References for products, prizes, booths and headshots.
      </p>
      <span className="studio-sr" role="status">{announcement}</span>
      <table aria-labelledby="vendors-heading">
        <thead>
          <tr>
            <th scope="col">Logos</th>
            <th scope="col">Vendor name</th>
            <th scope="col">Short names</th>
            <th scope="col">References</th>
            <th scope="col">Folder</th>
            <th scope="col"><span className="studio-sr">Remove</span></th>
          </tr>
        </thead>
        {rows.map((row, index) => {
          const name = row.name.trim() || 'row ' + (index + 1);
          const unassigned = isUnassigned(row);
          const open = expanded.has(row.id);
          const extra = row.assets.filter(asset => asset.kind !== 'logo').length;
          const hasProducts = row.products.length > 0;
          const photoCount = extra ? extra + (extra === 1 ? ' photo' : ' photos') : '';
          const summary = photoCount && hasProducts ? `${photoCount}, items` : photoCount || (hasProducts ? 'Items' : 'Add');
          return (
            <tbody key={row.id}>
              <tr className="matrix-row" data-vendor-id={row.id}
                data-unassigned={unassigned} {...dropTarget(row.id)}>
                <td className="matrix-assets" data-vendor-id={row.id} data-reference-kind="logo">
                  {images(row, name, 'logo')}
                </td>
                <td className="matrix-name">
                  <label htmlFor={row.id + 'name'}>Vendor name</label>
                  <div className="matrix-name-input">
                    <input id={row.id + 'name'} value={row.name} required pattern=".*\S.*" placeholder="Vendor name"
                      autoComplete="off" aria-label={'Vendor name for ' + name}
                      onFocus={() => { naming.current = !row.name.trim(); }}
                      onKeyDown={event => {
                        // Only shortcut Tab during initial naming. Ordinary editing keeps the normal tab order.
                        if (event.nativeEvent.isComposing || event.shiftKey || event.altKey || event.metaKey || event.ctrlKey) return;
                        if (event.key !== 'Enter' && !(event.key === 'Tab' && naming.current && row.name.trim())) return;
                        const next = rows.slice(index + 1).find(item => !item.name.trim());
                        if (!next) return;
                        event.preventDefault();
                        document.getElementById(next.id + 'name')?.focus();
                      }}
                      onChange={event => patch(row, { name: event.target.value })} />
                    {unassigned && named.length > 0 && (
                      <span className="matrix-assign" title="Assign to an existing vendor">
                        <ChevronDown size={16} aria-hidden="true" />
                        <select aria-label={'Assign ' + name + ' to an existing vendor'}
                          disabled={uploadDisabled} value="" onChange={event => {
                            onChange(assignVendor(rows, row, event.target.value));
                            setAnnouncement('Assigned ' + name + ' to ' + event.target.selectedOptions[0].text + '.');
                          }}>
                          <option disabled value="">Assign to existing…</option>
                          {named.map(vendor => <option key={vendor.id} value={vendor.id}>{vendor.name.trim()}</option>)}
                        </select>
                      </span>
                    )}
                  </div>
                </td>
                <td className="matrix-aliases">
                  <label htmlFor={row.id + 'aliases'}>Short names</label>
                  <TagInput
                    id={row.id + 'aliases'}
                    values={row.aliases}
                    placeholder="MLH, EA"
                    title="Press Enter or comma to add each short name"
                    ariaLabel={'Short names for ' + name}
                    onChange={aliases => patch(row, { aliases })}
                  />
                </td>
                <td className="matrix-references">
                  <button type="button" className="matrix-expand" aria-expanded={open}
                    aria-controls={open ? row.id + '-references' : undefined}
                    aria-label={(open ? 'Hide' : 'Show') + ' references for ' + name + ', ' + summary}
                    onClick={() => toggle(row.id)}>
                    <ChevronRight size={15} aria-hidden="true" />
                    <span className="matrix-desktop">{summary}</span>
                    <span className="matrix-mobile">References{extra > 0 ? ` (${extra})` : hasProducts ? ' (items)' : ''}</span>
                  </button>
                </td>
                <td className="matrix-folder">
                  <label htmlFor={row.id + 'folder'}>Folder</label>
                  <input type="checkbox" id={row.id + 'folder'} checked={row.wantFolder}
                    aria-label={'Folder for ' + name} aria-describedby="folder-help"
                    onChange={event => patch(row, { wantFolder: event.target.checked })} />
                </td>
                <td className="matrix-remove">
                  <button type="button" title={'Remove ' + name} aria-label={'Remove ' + name}
                    disabled={uploadDisabled} onClick={() => removeVendor(row, index)}>
                    <Trash2 size={16} />
                  </button>
                </td>
              </tr>
              {open && details(row, name)}
            </tbody>
          );
        })}
      </table>
      <p className="studio-hint" id="folder-help">
        Click any image to preview it. Hold and drag to move it. Uncheck Folder to skip a vendor’s export folder.
      </p>
      {preview && viewing && photo && (
        <LoupeDialog
          transparentBackdrop
          photo={{
            id: assetKey(photo), filename: photo.original_filename,
            file_exists: true, full_url: photo.preview_url,
          }}
          index={preview.index}
          count={viewing.assets.length}
          onDismiss={() => setPreview(undefined)}
          actions={{ onStepPhoto(delta) {
            const index = preview.index + delta;
            if (viewing.assets[index]) setPreview({ rowId: viewing.id, index });
          } }}
          vendorPicker={(
            <div className="reference-assignments">
              <label>
                Vendor
                <select
                  aria-label="Move reference to vendor"
                  value={viewing.id}
                  onChange={event => move(preview, { rowId: event.target.value })}
                >
                  {rows.map((row, i) => (
                    <option key={row.id} value={row.id}>
                      {row.name.trim() || `Unassigned (row ${i + 1})`}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Image type
                <select aria-label="Image type" value={photo.kind} onChange={event => {
                  if (isReferenceKind(event.target.value)) move(preview, { rowId: viewing.id, kind: event.target.value });
                }}>
                  {Object.entries(assetKindLabels).map(([kind, label]) => (
                    <option key={kind} value={kind} disabled={viewing.assets.some(
                      asset => asset !== photo && sourceKey(asset) === sourceKey(photo) && asset.kind === kind,
                    )}>{label}</option>
                  ))}
                </select>
              </label>
            </div>
          )}
          decisions={(
            <button type="button" aria-label={'Remove ' + photo.original_filename}
              onClick={() => removeAsset(preview)}>
              <Trash2 size={16} aria-hidden="true" />Remove
            </button>
          )}
        />
      )}
    </div>
  );
}
