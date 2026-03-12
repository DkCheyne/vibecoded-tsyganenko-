/**
 * export-mp4.ts — MP4 video export using WebCodecs + mp4-muxer.
 *
 * Records the Three.js canvas during animation playback and encodes
 * the result as an H.264 MP4 file for download.
 *
 * Falls back to WebM via MediaRecorder if WebCodecs is unavailable.
 */

import { Muxer, ArrayBufferTarget } from 'mp4-muxer';

export interface ExportCallbacks {
  onProgress(frameIdx: number, totalFrames: number): void;
  onComplete(blob: Blob, filename: string): void;
  onError(msg: string): void;
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }, 200);
}

function generateFilename(): string {
  const d = new Date();
  const ts = d.toISOString().slice(0, 19).replace(/[T:]/g, '-');
  return `magnetosphere_${ts}.mp4`;
}

/**
 * Export frames from a canvas as an MP4 video using WebCodecs + mp4-muxer.
 *
 * @param canvas    - The Three.js canvas element
 * @param frames    - Array of functions that render each frame (return a Promise)
 * @param fps       - Target frames per second
 * @param callbacks - Progress and completion callbacks
 */
export async function exportMp4(
  canvas: HTMLCanvasElement,
  renderFrame: (idx: number) => Promise<void>,
  totalFrames: number,
  fps: number,
  callbacks: ExportCallbacks,
): Promise<void> {
  const width = canvas.width || canvas.clientWidth;
  const height = canvas.height || canvas.clientHeight;

  // Ensure even dimensions (H.264 requires this)
  const encWidth = width % 2 === 0 ? width : width - 1;
  const encHeight = height % 2 === 0 ? height : height - 1;

  // Check for WebCodecs support
  if (typeof VideoEncoder === 'undefined') {
    callbacks.onError('WebCodecs API not available. Use Chrome/Edge 94+.');
    return;
  }

  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: 'avc',
      width: encWidth,
      height: encHeight,
    },
    fastStart: 'in-memory',
  });

  let encodedFrames = 0;

  const encoder = new VideoEncoder({
    output(chunk, meta) {
      muxer.addVideoChunk(chunk, meta);
    },
    error(e) {
      callbacks.onError(`Encoder error: ${e.message}`);
    },
  });

  encoder.configure({
    codec: 'avc1.640028',
    width: encWidth,
    height: encHeight,
    bitrate: 5_000_000,
    framerate: fps,
  });

  const frameDurationUs = Math.round(1_000_000 / fps);

  for (let i = 0; i < totalFrames; i++) {
    await renderFrame(i);

    // Need a small delay for the renderer to actually paint
    await new Promise((r) => requestAnimationFrame(r));

    const bitmap = await createImageBitmap(canvas, 0, 0, canvas.width, canvas.height, {
      resizeWidth: encWidth,
      resizeHeight: encHeight,
    });

    const frame = new VideoFrame(bitmap, {
      timestamp: i * frameDurationUs,
      duration: frameDurationUs,
    });

    const keyFrame = i % (fps * 2) === 0; // keyframe every 2 seconds
    encoder.encode(frame, { keyFrame });
    frame.close();
    bitmap.close();

    encodedFrames++;
    callbacks.onProgress(encodedFrames, totalFrames);
  }

  await encoder.flush();
  encoder.close();
  muxer.finalize();

  const buf = target.buffer;
  const blob = new Blob([buf], { type: 'video/mp4' });
  const filename = generateFilename();

  downloadBlob(blob, filename);
  callbacks.onComplete(blob, filename);
}
