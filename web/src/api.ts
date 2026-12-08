export interface PhotoInfo {
  id: string;
  name: string;
  width: number;
  height: number;
  version: number;
}

export type JobState = "queued" | "running" | "done" | "failed";

export interface JobInfo {
  id: string;
  photo_id: string;
  kind: string;
  state: JobState;
  seconds: number | null;
  error: string | null;
}

export type Quality = "fast" | "pro";
export type Scale = 1 | 2 | 4;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    const body = await response.text();
    let detail = body;
    try {
      const parsed: { detail?: string } = JSON.parse(body);
      detail = parsed.detail ?? body;
    } catch {
      // Body was not JSON; keep the raw text as the detail.
    }
    throw new ApiError(
      `${init.method ?? "GET"} ${path} failed (${response.status}): ${detail}`,
      response.status,
    );
  }
  return (await response.json()) as T;
}

export function uploadPhoto(file: File): Promise<PhotoInfo> {
  const form = new FormData();
  form.append("file", file);
  return request<PhotoInfo>("/api/photos", { method: "POST", body: form });
}

export function getPhoto(id: string): Promise<PhotoInfo> {
  return request<PhotoInfo>(`/api/photos/${id}`, { method: "GET" });
}

export function enhance(id: string, quality: Quality, scale: Scale): Promise<JobInfo> {
  return request<JobInfo>(`/api/photos/${id}/enhance`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quality, scale }),
  });
}

export function erase(id: string, mask: Blob): Promise<JobInfo> {
  const form = new FormData();
  form.append("mask", mask, "mask.png");
  return request<JobInfo>(`/api/photos/${id}/erase`, { method: "POST", body: form });
}

export function undo(id: string): Promise<PhotoInfo> {
  return request<PhotoInfo>(`/api/photos/${id}/undo`, { method: "POST" });
}

export function getJob(id: string): Promise<JobInfo> {
  return request<JobInfo>(`/api/jobs/${id}`, { method: "GET" });
}

export function previewUrl(photo: PhotoInfo, version: number): string {
  return `/api/photos/${photo.id}/versions/${version}/preview.jpg`;
}

export function downloadUrl(photo: PhotoInfo): string {
  return `/api/photos/${photo.id}/download`;
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** Poll until the job finishes; resolves with the final job or throws with the server's error. */
export async function waitForJob(job: JobInfo, intervalMs: number): Promise<JobInfo> {
  let current = job;
  while (current.state === "queued" || current.state === "running") {
    await sleep(intervalMs);
    current = await getJob(current.id);
  }
  if (current.state === "failed") {
    throw new ApiError(current.error ?? `Job ${current.id} failed`, 500);
  }
  return current;
}
