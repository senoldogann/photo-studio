/** Mask painting on a canvas laid over the image. Strokes are opaque; CSS makes them translucent. */
export class Brush {
  private readonly ctx: CanvasRenderingContext2D;
  private drawing = false;
  private last: { x: number; y: number } | null = null;
  private painted = false;
  size = 36;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly onChange: (hasMask: boolean) => void,
  ) {
    const ctx = canvas.getContext("2d");
    if (ctx === null) {
      throw new Error("2D canvas context unavailable");
    }
    this.ctx = ctx;
    canvas.addEventListener("pointerdown", (e) => this.start(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", () => this.end());
    canvas.addEventListener("pointerleave", () => this.end());
  }

  /** Match the canvas to the image's pixel size (keeps strokes aligned with image pixels). */
  resize(width: number, height: number): void {
    this.canvas.width = width;
    this.canvas.height = height;
    this.clear();
  }

  clear(): void {
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this.painted = false;
    this.onChange(false);
  }

  get hasMask(): boolean {
    return this.painted;
  }

  toBlob(): Promise<Blob> {
    return new Promise((resolve, reject) => {
      this.canvas.toBlob((blob) => {
        if (blob === null) {
          reject(new Error("Could not export the brush mask"));
          return;
        }
        resolve(blob);
      }, "image/png");
    });
  }

  private point(e: PointerEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * this.canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * this.canvas.height,
    };
  }

  private pixelSize(): number {
    const rect = this.canvas.getBoundingClientRect();
    return this.size * (this.canvas.width / Math.max(1, rect.width));
  }

  private start(e: PointerEvent): void {
    this.drawing = true;
    this.canvas.setPointerCapture(e.pointerId);
    this.last = this.point(e);
    this.stroke(this.last, this.last);
  }

  private move(e: PointerEvent): void {
    if (!this.drawing || this.last === null) {
      return;
    }
    const next = this.point(e);
    this.stroke(this.last, next);
    this.last = next;
  }

  private end(): void {
    this.drawing = false;
    this.last = null;
  }

  private stroke(from: { x: number; y: number }, to: { x: number; y: number }): void {
    const ctx = this.ctx;
    ctx.strokeStyle = "rgb(255 64 64)";
    ctx.lineWidth = this.pixelSize();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    if (!this.painted) {
      this.painted = true;
      this.onChange(true);
    }
  }
}
