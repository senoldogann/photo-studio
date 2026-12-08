import type { JobInfo, PhotoInfo, Quality, Scale } from "./api";
import * as api from "./api";
import { Brush } from "./brush";

type ThumbState = "idle" | "working" | "done" | "failed";

interface Entry {
  photo: PhotoInfo;
  state: ThumbState;
  element: HTMLLIElement;
}

const QUALITY_HINTS: Record<Quality, string> = {
  fast: "Sharpens and denoises in seconds, faithful to the original.",
  pro: "Diffusion restoration (SeedVR2). Most detail, about 1 to 3 minutes per photo.",
};
const POLL_MS: Record<Quality | "erase", number> = { fast: 150, pro: 1000, erase: 100 };

function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (element === null) {
    throw new Error(`Missing element #${id}`);
  }
  return element as T;
}

const ui = {
  fileInput: byId<HTMLInputElement>("file-input"),
  enhanceAll: byId<HTMLButtonElement>("enhance-all"),
  downloadAll: byId<HTMLButtonElement>("download-all"),
  thumbs: byId<HTMLUListElement>("thumbs"),
  stage: byId<HTMLElement>("stage"),
  dropzone: byId<HTMLDivElement>("dropzone"),
  viewer: byId<HTMLDivElement>("viewer"),
  frame: byId<HTMLDivElement>("frame"),
  before: byId<HTMLImageElement>("img-before"),
  after: byId<HTMLImageElement>("img-after"),
  divider: byId<HTMLDivElement>("divider"),
  brushCanvas: byId<HTMLCanvasElement>("brush"),
  busy: byId<HTMLDivElement>("busy"),
  busyText: byId<HTMLSpanElement>("busy-text"),
  qualityHint: byId<HTMLParagraphElement>("quality-hint"),
  enhance: byId<HTMLButtonElement>("enhance"),
  brushSize: byId<HTMLInputElement>("brush-size"),
  brushToggle: byId<HTMLButtonElement>("brush-toggle"),
  brushClear: byId<HTMLButtonElement>("brush-clear"),
  erase: byId<HTMLButtonElement>("erase"),
  meta: byId<HTMLDListElement>("meta"),
  undo: byId<HTMLButtonElement>("undo"),
  download: byId<HTMLButtonElement>("download"),
  toast: byId<HTMLDivElement>("toast"),
};

const entries = new Map<string, Entry>();
let selected: string | null = null;
let quality: Quality = "fast";
let scale: Scale = 2;
let busy = false;
let painting = false;
let toastTimer = 0;

const brush = new Brush(ui.brushCanvas, () => refreshControls());

function toast(message: string, isError: boolean): void {
  ui.toast.textContent = message;
  ui.toast.classList.toggle("error", isError);
  ui.toast.hidden = false;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    ui.toast.hidden = true;
  }, 5000);
}

function current(): Entry | null {
  return selected === null ? null : (entries.get(selected) ?? null);
}

function setThumbState(entry: Entry, state: ThumbState): void {
  entry.state = state;
  const badge = entry.element.querySelector(".thumb-state");
  if (badge !== null) {
    badge.className = `thumb-state ${state}`;
  }
}

function refreshControls(): void {
  const entry = current();
  const has = entry !== null;
  ui.enhance.disabled = !has || busy;
  ui.brushToggle.disabled = !has || busy;
  ui.brushClear.disabled = !brush.hasMask || busy;
  ui.erase.disabled = !has || busy || !brush.hasMask;
  ui.undo.disabled = !has || busy || (entry?.photo.version ?? 0) === 0;
  ui.download.disabled = !has;
  ui.enhanceAll.disabled = entries.size === 0 || busy;
  ui.downloadAll.disabled = entries.size === 0;
  ui.brushToggle.classList.toggle("on", painting);
  ui.brushToggle.textContent = painting ? "Painting" : "Paint";
  ui.qualityHint.textContent = QUALITY_HINTS[quality];
}

function setBusy(text: string | null): void {
  busy = text !== null;
  ui.busy.hidden = !busy;
  ui.busyText.textContent = text ?? "";
  refreshControls();
}

function setSplit(percent: number): void {
  const clamped = Math.min(100, Math.max(0, percent));
  ui.frame.style.setProperty("--split", `${clamped}%`);
  ui.divider.setAttribute("aria-valuenow", String(Math.round(clamped)));
}

function renderMeta(photo: PhotoInfo): void {
  const rows: [string, string][] = [
    ["File", photo.name],
    ["Size", `${photo.width} x ${photo.height}`],
    ["Edits", String(photo.version)],
  ];
  ui.meta.replaceChildren(
    ...rows.flatMap(([key, value]) => {
      const dt = document.createElement("dt");
      dt.textContent = key;
      const dd = document.createElement("dd");
      dd.textContent = value;
      dd.title = value;
      return [dt, dd];
    }),
  );
}

function loadImage(img: HTMLImageElement, src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Could not load ${src}`));
    img.src = src;
  });
}

async function show(id: string): Promise<void> {
  const entry = entries.get(id);
  if (entry === undefined) {
    return;
  }
  selected = id;
  for (const other of entries.values()) {
    other.element.classList.toggle("active", other.photo.id === id);
  }
  ui.dropzone.hidden = true;
  ui.viewer.hidden = false;
  const { photo } = entry;
  const edited = photo.version > 0;
  await Promise.all([
    loadImage(ui.before, api.previewUrl(photo, 0)),
    loadImage(ui.after, api.previewUrl(photo, photo.version)),
  ]);
  ui.frame.classList.toggle("single", !edited);
  brush.resize(ui.after.naturalWidth, ui.after.naturalHeight);
  renderMeta(photo);
  refreshControls();
}

function addThumb(photo: PhotoInfo): Entry {
  const li = document.createElement("li");
  li.className = "thumb";
  li.title = photo.name;
  const img = document.createElement("img");
  img.alt = photo.name;
  img.loading = "lazy";
  img.src = api.previewUrl(photo, 0);
  const badge = document.createElement("span");
  badge.className = "thumb-state idle";
  li.append(img, badge);
  li.addEventListener("click", () => void show(photo.id));
  ui.thumbs.append(li);
  const entry: Entry = { photo, state: "idle", element: li };
  entries.set(photo.id, entry);
  return entry;
}

async function addFiles(files: Iterable<File>): Promise<void> {
  const images = [...files].filter((file) => file.type.startsWith("image/"));
  if (images.length === 0) {
    return;
  }
  const uploaded = await Promise.all(images.map((file) => api.uploadPhoto(file)));
  for (const photo of uploaded) {
    addThumb(photo);
  }
  const first = uploaded[0];
  if (selected === null && first !== undefined) {
    await show(first.id);
  }
  refreshControls();
}

async function refreshPhoto(entry: Entry): Promise<void> {
  entry.photo = await api.getPhoto(entry.photo.id);
  const img = entry.element.querySelector("img");
  if (img !== null) {
    img.src = api.previewUrl(entry.photo, entry.photo.version);
  }
  if (entry.photo.id === selected) {
    await show(entry.photo.id);
  }
}

async function runJob(
  entry: Entry,
  label: string,
  start: () => Promise<JobInfo>,
  pollMs: number,
): Promise<JobInfo> {
  setThumbState(entry, "working");
  const started = performance.now();
  const ticker = window.setInterval(() => {
    if (entry.photo.id === selected) {
      ui.busyText.textContent = `${label} ${((performance.now() - started) / 1000).toFixed(1)}s`;
    }
  }, 100);
  try {
    const job = await api.waitForJob(await start(), pollMs);
    await refreshPhoto(entry);
    setThumbState(entry, "done");
    return job;
  } catch (error) {
    setThumbState(entry, "failed");
    throw error;
  } finally {
    window.clearInterval(ticker);
  }
}

async function enhanceEntries(targets: Entry[]): Promise<void> {
  const chosen = quality;
  const size = scale;
  setBusy("Enhancing");
  try {
    let total = 0;
    for (const [index, entry] of targets.entries()) {
      const label = targets.length > 1 ? `Enhancing ${index + 1}/${targets.length}` : "Enhancing";
      const job = await runJob(
        entry,
        label,
        () => api.enhance(entry.photo.id, chosen, size),
        POLL_MS[chosen],
      );
      total += job.seconds ?? 0;
    }
    toast(`Enhanced ${targets.length} photo${targets.length > 1 ? "s" : ""} in ${total.toFixed(1)}s`, false);
  } finally {
    setBusy(null);
  }
}

function setPainting(on: boolean): void {
  painting = on;
  ui.frame.classList.toggle("painting", on);
  if (on) {
    ui.frame.classList.add("single");
  } else {
    const entry = current();
    ui.frame.classList.toggle("single", (entry?.photo.version ?? 0) === 0);
  }
  refreshControls();
}

function report(error: unknown): void {
  toast(error instanceof Error ? error.message : String(error), true);
}

// ---- event wiring ----

ui.fileInput.addEventListener("change", () => {
  const files = ui.fileInput.files;
  if (files !== null) {
    void addFiles(files).catch(report);
  }
  ui.fileInput.value = "";
});

for (const target of [ui.stage, ui.thumbs]) {
  target.addEventListener("dragover", (e) => {
    e.preventDefault();
    ui.stage.classList.add("hover");
  });
  target.addEventListener("dragleave", () => ui.stage.classList.remove("hover"));
  target.addEventListener("drop", (e) => {
    e.preventDefault();
    ui.stage.classList.remove("hover");
    const files = e.dataTransfer?.files;
    if (files !== undefined) {
      void addFiles(files).catch(report);
    }
  });
}

for (const button of document.querySelectorAll<HTMLButtonElement>("[data-quality]")) {
  button.addEventListener("click", () => {
    quality = button.dataset.quality === "pro" ? "pro" : "fast";
    for (const b of document.querySelectorAll("[data-quality]")) {
      b.classList.toggle("active", b === button);
    }
    refreshControls();
  });
}

for (const button of document.querySelectorAll<HTMLButtonElement>("[data-scale]")) {
  button.addEventListener("click", () => {
    const value = Number(button.dataset.scale);
    scale = value === 1 || value === 4 ? value : 2;
    for (const b of document.querySelectorAll("[data-scale]")) {
      b.classList.toggle("active", b === button);
    }
  });
}

ui.enhance.addEventListener("click", () => {
  const entry = current();
  if (entry !== null) {
    void enhanceEntries([entry]).catch(report);
  }
});

ui.enhanceAll.addEventListener("click", () => {
  void enhanceEntries([...entries.values()]).catch(report);
});

ui.brushSize.addEventListener("input", () => {
  brush.size = Number(ui.brushSize.value);
});
ui.brushToggle.addEventListener("click", () => setPainting(!painting));
ui.brushClear.addEventListener("click", () => brush.clear());

ui.erase.addEventListener("click", () => {
  const entry = current();
  if (entry === null || !brush.hasMask) {
    return;
  }
  setBusy("Removing");
  void brush
    .toBlob()
    .then((mask) => runJob(entry, "Removing", () => api.erase(entry.photo.id, mask), POLL_MS.erase))
    .then((job) => {
      brush.clear();
      setPainting(false);
      toast(`Removed in ${(job.seconds ?? 0).toFixed(2)}s`, false);
    })
    .catch(report)
    .finally(() => setBusy(null));
});

ui.undo.addEventListener("click", () => {
  const entry = current();
  if (entry === null) {
    return;
  }
  void api
    .undo(entry.photo.id)
    .then(() => refreshPhoto(entry))
    .catch(report);
});

function triggerDownload(photo: PhotoInfo): void {
  const link = document.createElement("a");
  link.href = api.downloadUrl(photo);
  link.download = "";
  link.click();
}

ui.download.addEventListener("click", () => {
  const entry = current();
  if (entry !== null) {
    triggerDownload(entry.photo);
  }
});

ui.downloadAll.addEventListener("click", () => {
  for (const entry of entries.values()) {
    triggerDownload(entry.photo);
  }
});

// Compare slider: drag anywhere on the frame (when not painting).
function splitFromEvent(e: PointerEvent): void {
  const rect = ui.frame.getBoundingClientRect();
  setSplit(((e.clientX - rect.left) / rect.width) * 100);
}

ui.frame.addEventListener("pointerdown", (e) => {
  if (painting || ui.frame.classList.contains("single")) {
    return;
  }
  ui.frame.setPointerCapture(e.pointerId);
  splitFromEvent(e);
  const move = (ev: PointerEvent): void => splitFromEvent(ev);
  const up = (): void => {
    ui.frame.removeEventListener("pointermove", move);
    ui.frame.removeEventListener("pointerup", up);
  };
  ui.frame.addEventListener("pointermove", move);
  ui.frame.addEventListener("pointerup", up);
});

ui.divider.addEventListener("keydown", (e) => {
  const now = Number(ui.divider.getAttribute("aria-valuenow") ?? "50");
  if (e.key === "ArrowLeft") setSplit(now - 5);
  if (e.key === "ArrowRight") setSplit(now + 5);
});

window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement) {
    return;
  }
  if (e.code === "Space" && !e.repeat) {
    e.preventDefault();
    ui.frame.classList.add("peek");
  } else if (e.key === "b" || e.key === "B") {
    if (current() !== null && !busy) setPainting(!painting);
  } else if ((e.metaKey || e.ctrlKey) && e.key === "z") {
    e.preventDefault();
    ui.undo.click();
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    ui.frame.classList.remove("peek");
  }
});

setSplit(50);
refreshControls();
