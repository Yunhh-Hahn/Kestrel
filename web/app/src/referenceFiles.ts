export const referenceExtensions = '.png,.jpg,.jpeg,.webp,.svg,.heic,.heif';
const extensions = referenceExtensions.split(',');

export type ReferenceSelection = File[] | DataTransfer;

function isFile(entry: FileSystemEntry): entry is FileSystemFileEntry {
  return entry.isFile && 'file' in entry && typeof entry.file === 'function';
}

function isDirectory(entry: FileSystemEntry): entry is FileSystemDirectoryEntry {
  return entry.isDirectory && 'createReader' in entry && typeof entry.createReader === 'function';
}

async function readEntry(entry: FileSystemEntry, files: File[]) {
  if (entry.name.startsWith('.')) return;
  if (isFile(entry)) {
    files.push(await new Promise<File>((resolve, reject) => entry.file(resolve, reject)));
    return;
  }
  if (!isDirectory(entry)) throw new Error(`Cannot read dropped entry: ${entry.name}`);
  const reader = entry.createReader();
  // A directory can be returned in several pages, even for a single drop.
  for (;;) {
    const entries = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!entries.length) break;
    for (const child of entries) await readEntry(child, files);
  }
}

async function selectedFiles(selection: ReferenceSelection) {
  if (Array.isArray(selection)) return selection;
  // Capture all entries while the browser still grants access in the drop event.
  const roots = Array.from(selection.items, item => item.webkitGetAsEntry?.());
  if (!roots.some(entry => entry?.isDirectory)) return Array.from(selection.files);
  const files: File[] = [];
  for (const entry of roots) {
    if (entry) await readEntry(entry, files);
  }
  return files;
}

export async function referenceBatches(selection: ReferenceSelection) {
  const batches: File[][] = [];
  let batch: File[] = [];
  let bytes = 0;
  let skipped = 0;
  for (const file of await selectedFiles(selection)) {
    if ((file.webkitRelativePath || file.name).split('/').some(part => part.startsWith('.'))) continue;
    if (!extensions.some(ext => file.name.toLowerCase().endsWith(ext))) {
      skipped++;
      continue;
    }
    // Leave room for multipart headers under the 512 MiB request ceiling.
    // Large individual files get their own request. Folder size is unrestricted.
    if (batch.length && (batch.length >= 32 || bytes + file.size > 256 * 1024 * 1024)) {
      batches.push(batch);
      batch = [];
      bytes = 0;
    }
    batch.push(file);
    bytes += file.size;
  }
  if (batch.length) batches.push(batch);
  return { batches, skipped };
}
