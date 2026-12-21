/*
 * Shares a screen with the Lab, the way a video call does (getDisplayMedia), and shrinks each
 * frame to a few pixels of brightness for a workflow to watch. The page can see what you share,
 * but can't press keys in other apps: the keys it presses go to the practice game, which listens.
 */

export class ScreenFeed {
  private video = document.createElement("video");
  private canvas = document.createElement("canvas");
  private ctx = this.canvas.getContext("2d", { willReadFrequently: true })!;

  private constructor(private stream: MediaStream) {
    this.video.srcObject = stream;
    this.video.muted = true;
    this.video.playsInline = true;
  }

  static supported = () => typeof navigator !== "undefined" && !!navigator.mediaDevices?.getDisplayMedia;

  /** Asks which window, tab or screen to share. Throws if the person declines. */
  static async start(onEnded: () => void): Promise<ScreenFeed> {
    const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 30 }, audio: false });
    const feed = new ScreenFeed(stream);
    stream.getVideoTracks()[0]?.addEventListener("ended", onEnded);
    await feed.video.play();
    return feed;
  }

  /** The latest frame as width × height brightnesses (0…1), row by row; null before the first frame. */
  grab(width: number, height: number): Float32Array | null {
    if (this.video.readyState < 2) return null;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.ctx.imageSmoothingQuality = "medium";
    this.ctx.drawImage(this.video, 0, 0, width, height);
    const rgba = this.ctx.getImageData(0, 0, width, height).data;
    const out = new Float32Array(width * height);
    for (let i = 0; i < out.length; i += 1) out[i] = (rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2]) / 765;
    return out;
  }

  stop() {
    for (const t of this.stream.getTracks()) t.stop();
  }
}

/** Where the Lab sends key presses: the practice game listens on the same channel. */
export const KEY_CHANNEL = "webnn-playground/keys";

export const practiceGameUrl = () => `${import.meta.env.BASE_URL}practice-game.html`;
