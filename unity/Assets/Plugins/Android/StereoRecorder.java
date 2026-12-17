package com.spatiallive.recording;

import android.content.Context;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureFailure;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.view.Surface;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Records the Quest's RGB cameras (Camera2) straight into hardware HEVC encoders, one MP4 per camera, with
 * per-frame capture metadata. No pixel ever reaches the CPU, so no frame is dropped for lack of CPU time.
 *
 * Per camera <label> (left / right), in the recording directory:
 *   <label>.mp4           HEVC; sample presentation times are the sensor timestamps (us)
 *   <label>_capture.csv   one line per capture result: frame number, sensor timestamp (ns), exposure, frame
 *                         duration, rolling-shutter skew, ISO, and the monotonic / boot clocks at the callback
 *   <label>_encoded.csv   one line per encoded sample: presentation time (us), bytes, key frame
 *   <label>_events.csv    failed captures and lost buffers
 * cameras.json             Camera2 characteristics of every camera used (intrinsics, distortion, lens pose, ...)
 *
 * All Camera2 and encoder callbacks of one camera run on that camera's own thread.
 */
public final class StereoRecorder {
    private static final String TAG = "SpatialLiveStereoRecorder";
    private static final String MIME = MediaFormat.MIMETYPE_VIDEO_HEVC;

    private final Context context;
    private final List<Stream> streams = new ArrayList<>();
    private volatile String state = "idle";  // idle, starting, recording, stopping, stopped, failed
    private volatile String error = "";
    private volatile boolean released = true;  // false from start() until stop has closed every camera and file

    public StereoRecorder(Context context) {
        this.context = context.getApplicationContext();
    }

    // ---------------------------------------------------------------- public API (called from Unity)

    /** Starts both cameras. Returns "" or an error; the cameras open asynchronously (see status()). */
    public synchronized String start(String directory, int width, int height, int fps, int bitrate) {
        if (state.equals("starting") || state.equals("recording") || state.equals("stopping"))
            return "already " + state;
        streams.clear();
        error = "";
        released = false;
        try {
            File dir = new File(directory);
            if (!dir.isDirectory() && !dir.mkdirs()) return "cannot create " + directory;
            CameraManager manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
            String[] ids = rgbCameraIds(manager);
            JSONObject cameras = new JSONObject();
            for (int i = 0; i < 2; i++) {
                if (ids[i] == null) return "no Camera2 device for the " + (i == 0 ? "left" : "right") + " RGB camera";
                cameras.put(i == 0 ? "left" : "right", describe(manager, ids[i]));
            }
            write(new File(dir, "cameras.json"), cameras.toString(2));
            state = "starting";
            for (int i = 0; i < 2; i++) {
                Stream stream = new Stream(manager, ids[i], i == 0 ? "left" : "right", dir, width, height, fps, bitrate);
                streams.add(stream);
                stream.start();
            }
            return "";
        } catch (Exception e) {
            fail("start: " + e);
            stopNow();
            released = true;
            return error;
        }
    }

    /** Stops on a background thread; poll status() until "released" is true. */
    public synchronized void stop() {
        // A failed camera still holds the other one and the encoders: release them too.
        if (streams.isEmpty() || state.equals("stopping") || state.equals("stopped")) return;
        if (!state.equals("failed")) state = "stopping";
        new Thread(this::stopNow, "SpatialLiveStereoRecorderStop").start();
    }

    /** JSON: state, error, and per camera the counts so far. */
    public String status() {
        try {
            JSONObject json = new JSONObject();
            boolean allRecording = !streams.isEmpty();
            JSONArray list = new JSONArray();
            for (Stream s : new ArrayList<>(streams)) {
                list.put(s.status());
                allRecording &= s.capturing;
            }
            if (state.equals("starting") && allRecording) state = "recording";
            json.put("state", state);
            json.put("error", error);
            json.put("released", released);
            json.put("cameras", list);
            return json.toString();
        } catch (Exception e) {
            return "{\"state\":\"failed\",\"error\":\"status: " + e.getMessage() + "\"}";
        }
    }

    /** Camera2 characteristics of the two RGB cameras, as JSON, without opening them. */
    public String describeCameras() {
        try {
            CameraManager manager = (CameraManager) context.getSystemService(Context.CAMERA_SERVICE);
            String[] ids = rgbCameraIds(manager);
            JSONObject json = new JSONObject();
            for (int i = 0; i < 2; i++) if (ids[i] != null) json.put(i == 0 ? "left" : "right", describe(manager, ids[i]));
            return json.toString();
        } catch (Exception e) {
            return "{\"error\":\"" + e.getMessage() + "\"}";
        }
    }

    // ---------------------------------------------------------------- internals

    private void stopNow() {
        for (Stream s : new ArrayList<>(streams)) s.stop();
        for (Stream s : new ArrayList<>(streams)) s.awaitFinished(5000);
        if (!state.equals("failed")) state = "stopped";
        released = true;
        Log.i(TAG, "stopped: " + status());
    }

    private void fail(String message) {
        Log.e(TAG, message);
        if (error.isEmpty()) error = message;
        state = "failed";
    }

    private static final CameraCharacteristics.Key<Integer> POSITION =
            new CameraCharacteristics.Key<>("com.meta.extra_metadata.position", Integer.class);
    private static final CameraCharacteristics.Key<Integer> SOURCE =
            new CameraCharacteristics.Key<>("com.meta.extra_metadata.camera_source", Integer.class);

    /** [left id, right id]: Meta's RGB passthrough cameras by their position metadata; 50 / 51 as fallback. */
    private static String[] rgbCameraIds(CameraManager manager) throws CameraAccessException {
        String[] ids = new String[2];
        for (String id : manager.getCameraIdList()) {
            CameraCharacteristics c = manager.getCameraCharacteristics(id);
            Integer position = safeGet(c, POSITION);
            Integer source = safeGet(c, SOURCE);
            if (position != null && source != null && source == 0 && position >= 0 && position < 2) ids[position] = id;
        }
        List<String> all = new ArrayList<>();
        Collections.addAll(all, manager.getCameraIdList());
        if (ids[0] == null && all.contains("50")) ids[0] = "50";
        if (ids[1] == null && all.contains("51")) ids[1] = "51";
        return ids;
    }

    private static <T> T safeGet(CameraCharacteristics c, CameraCharacteristics.Key<T> key) {
        try { return c.get(key); } catch (Exception e) { return null; }
    }

    private static JSONObject describe(CameraManager manager, String id) throws Exception {
        CameraCharacteristics c = manager.getCameraCharacteristics(id);
        JSONObject json = new JSONObject();
        json.put("camera_id", id);
        json.put("position", safeGet(c, POSITION));
        json.put("camera_source", safeGet(c, SOURCE));
        putFloats(json, "lens_intrinsic_calibration_fx_fy_cx_cy_s", c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION));
        putFloats(json, "lens_distortion", c.get(CameraCharacteristics.LENS_DISTORTION));
        putFloats(json, "lens_pose_translation", c.get(CameraCharacteristics.LENS_POSE_TRANSLATION));
        putFloats(json, "lens_pose_rotation_xyzw", c.get(CameraCharacteristics.LENS_POSE_ROTATION));
        Integer reference = c.get(CameraCharacteristics.LENS_POSE_REFERENCE);
        json.put("lens_pose_reference", reference == null ? JSONObject.NULL : reference);  // 1 = GYROSCOPE
        Integer timestampSource = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
        json.put("timestamp_source", timestampSource == null ? JSONObject.NULL : timestampSource);  // 0 UNKNOWN, 1 REALTIME
        android.graphics.Rect active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (active != null) json.put("active_array", new JSONArray(new int[]{active.left, active.top, active.width(), active.height()}));
        android.util.Size pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE);
        if (pixels != null) json.put("pixel_array", new JSONArray(new int[]{pixels.getWidth(), pixels.getHeight()}));
        Range<Integer>[] fps = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
        JSONArray fpsJson = new JSONArray();
        if (fps != null) for (Range<Integer> r : fps) fpsJson.put(r.getLower() + "-" + r.getUpper());
        json.put("ae_target_fps_ranges", fpsJson);
        return json;
    }

    private static void putFloats(JSONObject json, String name, float[] values) throws Exception {
        if (values == null) { json.put(name, JSONObject.NULL); return; }
        JSONArray array = new JSONArray();
        for (float v : values) array.put((double) v);
        json.put(name, array);
    }

    private static void write(File file, String text) throws IOException {
        try (FileWriter w = new FileWriter(file)) { w.write(text); }
    }

    /** One camera: Camera2 -> encoder input surface -> HEVC -> MP4, plus its metadata logs. */
    private final class Stream {
        final CameraManager manager;
        final String id, label;
        final File dir;
        final int width, height, fps, bitrate;
        final HandlerThread thread;
        final Handler handler;
        final CountDownLatch finished = new CountDownLatch(1);
        MediaCodec encoder;
        Surface surface;
        MediaMuxer muxer;
        int track = -1;
        boolean muxerStarted;
        CameraDevice camera;
        CameraCaptureSession session;
        BufferedWriter captureLog, encodedLog, eventLog;
        volatile boolean capturing;
        volatile long captured, failed, lost, encoded, encodedBytes, lastSensorTimestamp;
        volatile String streamError = "";

        Stream(CameraManager manager, String id, String label, File dir, int width, int height, int fps, int bitrate) {
            this.manager = manager; this.id = id; this.label = label; this.dir = dir;
            this.width = width; this.height = height; this.fps = fps; this.bitrate = bitrate;
            thread = new HandlerThread("SpatialLiveStereo-" + label);
            thread.start();
            handler = new Handler(thread.getLooper());
        }

        void start() throws Exception {
            captureLog = new BufferedWriter(new FileWriter(new File(dir, label + "_capture.csv")));
            captureLog.write("frame_number,sensor_timestamp_ns,exposure_ns,frame_duration_ns,rolling_shutter_skew_ns,iso,callback_monotonic_ns,callback_boottime_ns\n");
            encodedLog = new BufferedWriter(new FileWriter(new File(dir, label + "_encoded.csv")));
            encodedLog.write("sample,presentation_us,bytes,key_frame\n");
            eventLog = new BufferedWriter(new FileWriter(new File(dir, label + "_events.csv")));
            eventLog.write("monotonic_ns,event,frame_number,detail\n");

            MediaFormat format = MediaFormat.createVideoFormat(MIME, width, height);
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            format.setInteger(MediaFormat.KEY_BIT_RATE, bitrate);
            format.setInteger(MediaFormat.KEY_FRAME_RATE, fps);
            format.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            format.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR);
            encoder = MediaCodec.createEncoderByType(MIME);
            encoder.setCallback(encoderCallback, handler);
            encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            surface = encoder.createInputSurface();
            encoder.start();
            muxer = new MediaMuxer(new File(dir, label + ".mp4").getPath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            manager.openCamera(id, cameraCallback, handler);
        }

        void stop() {
            handler.post(() -> {
                try {
                    if (session != null) { try { session.stopRepeating(); } catch (Exception ignored) { } session.close(); session = null; }
                    if (camera != null) { camera.close(); camera = null; }
                    capturing = false;
                    if (encoder != null) encoder.signalEndOfInputStream();
                    else finish();
                } catch (Exception e) {
                    streamFail("stop: " + e);
                    finish();
                }
            });
        }

        void awaitFinished(long ms) {
            try {
                if (!finished.await(ms, TimeUnit.MILLISECONDS)) { streamFail("encoder did not finish in " + ms + " ms"); handler.post(this::finish); finished.await(1000, TimeUnit.MILLISECONDS); }
            } catch (InterruptedException ignored) { }
            thread.quitSafely();
        }

        /** Closes the file (the MP4 index is written on muxer.stop) and releases the encoder. Idempotent. */
        void finish() {
            if (finished.getCount() == 0) return;
            try { if (muxerStarted) muxer.stop(); } catch (Exception e) { streamFail("muxer stop: " + e); }
            try { if (muxer != null) muxer.release(); } catch (Exception ignored) { }
            try { if (encoder != null) { encoder.stop(); encoder.release(); } } catch (Exception ignored) { }
            try { if (surface != null) surface.release(); } catch (Exception ignored) { }
            for (BufferedWriter w : new BufferedWriter[]{captureLog, encodedLog, eventLog})
                try { if (w != null) w.close(); } catch (IOException ignored) { }
            muxer = null; encoder = null; surface = null;
            finished.countDown();
        }

        void streamFail(String message) {
            streamError = message;
            fail(label + " " + message);
        }

        void event(String name, long frame, String detail) {
            try { eventLog.write(System.nanoTime() + "," + name + "," + frame + "," + detail.replace(',', ';') + "\n"); }
            catch (IOException ignored) { }
        }

        JSONObject status() throws Exception {
            JSONObject json = new JSONObject();
            json.put("label", label); json.put("camera_id", id); json.put("capturing", capturing);
            json.put("captured", captured); json.put("failed", failed); json.put("lost", lost);
            json.put("encoded", encoded); json.put("encoded_mb", encodedBytes / 1e6);
            json.put("last_sensor_timestamp_ns", lastSensorTimestamp); json.put("error", streamError);
            return json;
        }

        final CameraDevice.StateCallback cameraCallback = new CameraDevice.StateCallback() {
            @Override public void onOpened(CameraDevice device) {
                camera = device;
                try {
                    List<Surface> targets = new ArrayList<>();
                    targets.add(surface);
                    device.createCaptureSession(targets, sessionCallback, handler);
                } catch (Exception e) { streamFail("session: " + e); }
            }
            @Override public void onDisconnected(CameraDevice device) { event("disconnected", -1, ""); streamFail("camera disconnected (taken by another client?)"); device.close(); camera = null; capturing = false; }
            @Override public void onError(CameraDevice device, int code) { event("error", -1, "code " + code); streamFail("camera error " + code); device.close(); camera = null; capturing = false; }
        };

        final CameraCaptureSession.StateCallback sessionCallback = new CameraCaptureSession.StateCallback() {
            @Override public void onConfigured(CameraCaptureSession s) {
                session = s;
                try {
                    CaptureRequest.Builder request = camera.createCaptureRequest(CameraDevice.TEMPLATE_RECORD);
                    request.addTarget(surface);
                    request.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(fps, fps));
                    s.setRepeatingRequest(request.build(), captureCallback, handler);
                    capturing = true;
                    event("capturing", -1, width + "x" + height + " @" + fps + " " + bitrate + " bps");
                } catch (Exception e) { streamFail("request: " + e); }
            }
            @Override public void onConfigureFailed(CameraCaptureSession s) { streamFail("session configuration failed"); }
        };

        final CameraCaptureSession.CaptureCallback captureCallback = new CameraCaptureSession.CaptureCallback() {
            @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest request, TotalCaptureResult result) {
                long monotonic = System.nanoTime(), boot = SystemClock.elapsedRealtimeNanos();
                Long ts = result.get(CaptureResult.SENSOR_TIMESTAMP);
                Long exposure = result.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                Long duration = result.get(CaptureResult.SENSOR_FRAME_DURATION);
                Long skew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
                Integer iso = result.get(CaptureResult.SENSOR_SENSITIVITY);
                captured++;
                if (ts != null) lastSensorTimestamp = ts;
                try {
                    captureLog.write(result.getFrameNumber() + "," + n(ts) + "," + n(exposure) + "," + n(duration) + "," + n(skew) + "," + n(iso) + "," + monotonic + "," + boot + "\n");
                } catch (IOException e) { streamFail("capture log: " + e); }
            }
            @Override public void onCaptureFailed(CameraCaptureSession s, CaptureRequest request, CaptureFailure failure) {
                failed++;
                event("capture_failed", failure.getFrameNumber(), "reason " + failure.getReason() + (failure.wasImageCaptured() ? " image captured" : ""));
            }
            @Override public void onCaptureBufferLost(CameraCaptureSession s, CaptureRequest request, Surface target, long frameNumber) {
                lost++;
                event("buffer_lost", frameNumber, "");
            }
        };

        final MediaCodec.Callback encoderCallback = new MediaCodec.Callback() {
            @Override public void onInputBufferAvailable(MediaCodec codec, int index) { }  // surface input
            @Override public void onOutputFormatChanged(MediaCodec codec, MediaFormat format) {
                track = muxer.addTrack(format);
                muxer.start();
                muxerStarted = true;
            }
            @Override public void onOutputBufferAvailable(MediaCodec codec, int index, MediaCodec.BufferInfo info) {
                try {
                    boolean config = (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                    if (!config && info.size > 0 && muxerStarted) {
                        ByteBuffer data = codec.getOutputBuffer(index);
                        data.position(info.offset);
                        data.limit(info.offset + info.size);
                        muxer.writeSampleData(track, data, info);
                        encodedLog.write(encoded + "," + info.presentationTimeUs + "," + info.size + "," + ((info.flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0 ? 1 : 0) + "\n");
                        encoded++;
                        encodedBytes += info.size;
                    }
                    codec.releaseOutputBuffer(index, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) finish();
                } catch (Exception e) {
                    streamFail("encoder output: " + e);
                }
            }
            @Override public void onError(MediaCodec codec, MediaCodec.CodecException e) { streamFail("encoder: " + e.getDiagnosticInfo()); }
        };

        private String n(Object value) { return value == null ? "" : value.toString(); }
    }
}
