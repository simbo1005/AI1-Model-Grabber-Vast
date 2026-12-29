// Both OpenJutsu upload routes use this before giving a video to ComfyUI.
// VideoHelperSuite can read the audio lazily, even before the graph's
// H3SoundtrackOrSilence node gets to handle a missing stream.
import { execFile } from "node:child_process";
import { extname } from "node:path";
import { promisify } from "node:util";

const execute = promisify(execFile);
const inputOptions = ["-protocol_whitelist", "file", "-format_whitelist",
  "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"];

type Probe = {
  streams?: { codec_type: string; duration?: string }[];
  format?: { duration?: string };
};

// The caller owns a private upload directory and removes it on success,
// failure or cancellation. Never change the original upload in place.
export async function videoWithAudio(path: string, signal: AbortSignal): Promise<string> {
  const suffix = extname(path).toLowerCase();
  if (![".mp4", ".mov", ".mkv", ".webm", ".avi"].includes(suffix)) return path;
  const options = { signal, killSignal: "SIGKILL" as const, maxBuffer: 128 * 1024 };
  let info: Probe;
  try {
    const { stdout } = await execute("ffprobe", [
      "-v", "error", ...inputOptions, "-show_entries", "stream=codec_type,duration:format=duration",
      "-of", "json", "-i", path,
    ], { ...options, timeout: 15000 });
    info = JSON.parse(stdout);
  } catch (error) {
    // An unrecognized container is not evidence that audio is missing.
    // Leave it to the normal upload and video validation path.
    if ((error as NodeJS.ErrnoException).code === "ENOENT")
      throw new Error("OpenJutsu needs ffprobe from the FFmpeg package to check video sound.");
    if (signal.aborted) throw error;
    return path;
  }
  const video = info.streams?.find(s => s.codec_type === "video");
  if (!video || info.streams?.some(s => s.codec_type === "audio")) return path;

  const output = path + ".silent" + suffix;
  const codec = suffix === ".webm" ? "libopus" : suffix === ".avi" ? "pcm_s16le" : "aac";
  // Bound only the generated audio. With reordered video frames, -shortest
  // alone can cut the sound short by a few frames on older FFmpeg versions.
  const length = Number(video.duration) || Number(info.format?.duration);
  const known = Number.isFinite(length) && length > 0;
  try {
    await execute("ffmpeg", [
      "-nostdin", "-v", "error", "-n", ...inputOptions, "-i", path,
      "-f", "lavfi", ...(known ? ["-t", String(Math.ceil(length * 1000) / 1000)] : []),
      "-i", "anullsrc=r=48000:cl=stereo", "-map", "0:V:0", "-map", "1:a:0",
      "-c:v", "copy", "-c:a", codec, ...(known ? [] : ["-shortest"]), output,
    ], { ...options, timeout: 120000 });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error("OpenJutsu could not add a silent track. Check FFmpeg and temporary disk space, or try an MP4 upload.");
  }
  return output;
}
