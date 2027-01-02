package org.soccercam.livesender;

import android.graphics.SurfaceTexture;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaFormat;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.view.Surface;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayDeque;

/**
 * Opens the camera's picture on the phone's video chip, cuts out the view and encodes it again as
 * H.264. The picture stays in graphics memory all the way. Everything runs on one thread. A
 * panorama is also straightened in the same step ({@link Dewarp}), unless that is switched off. The
 * score goes on top ({@link Scoreboard}).
 */
final class CutOut implements Relay.VideoStage {
    private static final int MAX_WAITING = 40;
    /** The video chip can go silent without an error: give up on it after this long. */
    private static final long MAX_SILENCE_MS = 5_000;
    private static final long MAX_PAUSE_MS = 1_000;
    private static final String VERTEX = "attribute vec4 p; attribute vec2 t; uniform mat4 m; varying vec2 v;"
            + "void main() { gl_Position = p; v = (m * vec4(t, 0.0, 1.0)).xy; }";
    private static final String FRAGMENT = "#extension GL_OES_EGL_image_external : require\n"
            + "precision highp float; uniform samplerExternalOES s; varying vec2 v; void main() { gl_FragColor = texture2D(s, v); }";

    /** Each point of the view has a direction; where the camera saw it is found for each pixel. */
    private static final String STRAIGHT_VERTEX = "attribute vec4 p; uniform vec2 half_; uniform float shift; varying vec2 q;"
            + "void main() { gl_Position = p; q = vec2(p.x * half_.x, shift - p.y * half_.y); }";
    /**
     * The same sums as Dewarp.source. A wide view takes the mean of four places for each pixel (`apart` from its middle):
     * there the camera has about four pixels for one of the view, and thin lines would flicker.
     */
    private static final String STRAIGHT_FRAGMENT = "#extension GL_OES_EGL_image_external : require\n"
            + "precision highp float; uniform samplerExternalOES s; uniform mat4 m; uniform mat3 turn; uniform vec2 picture;"
            + "uniform float bend; uniform float apart; varying vec2 q;"
            + "vec4 at(vec2 p) { float b = bend; float k = p.x * p.x / ((b + 1.0) * (b + 1.0));"
            + "float c = (sqrt(max(0.0, k * k * b * b - (k + 1.0) * (k * b * b - 1.0))) - k * b) / (k + 1.0);"
            + "vec3 d = turn * vec3(p * (b + c) / (b + 1.0), c);"
            + "vec2 a = vec2(atan(d.x, d.z), atan(d.y, length(d.xz))) / picture + 0.5;"
            + "return texture2D(s, (m * vec4(a.x, 1.0 - a.y, 0.0, 1.0)).xy); }"
            + "void main() { if (apart == 0.0) { gl_FragColor = at(q); } else { vec2 e = vec2(apart, -apart);"
            + "gl_FragColor = 0.25 * (at(q + e.xx) + at(q + e.xy) + at(q + e.yx) + at(q + e.yy)); } }";

    /** The chip and the sizes, for the test result. */
    final String about;
    private final Relay.VideoOut out;
    private final ViewPath path;
    private final Relay.CutSettings settings;
    /** Null when the picture is no panorama. */
    private final Dewarp dewarp;
    private final Scoreboard scoreboard;
    private final float[] pictureAngles = new float[2];
    private final HandlerThread thread = new HandlerThread("cut-out");
    private final Handler handler;
    private final ArrayDeque<Frame> waiting = new ArrayDeque<>();
    private final ArrayDeque<Integer> freeInputs = new ArrayDeque<>();
    private final ArrayDeque<Integer> pictures = new ArrayDeque<>();
    private boolean drawing;
    private boolean needKey = true;
    private boolean closed;
    /** The end, step by step: nothing more comes, the decoder knows, it has given everything, the encoder knows. */
    private boolean lastGiven;
    private boolean decoderTold;
    private boolean lastOpened;
    private boolean encoderTold;
    private final java.util.concurrent.CountDownLatch allOut = new java.util.concurrent.CountDownLatch(1);
    private volatile String failure;
    private volatile long lastOut = System.nanoTime();
    private long lastIn;

    private MediaCodec decoder;
    private MediaCodec encoder;
    private EGLDisplay display;
    private EGLContext context;
    private EGLSurface target;
    private Surface encoderSurface;
    private Surface decoderSurface;
    private SurfaceTexture texture;
    private int program;
    private int straight;
    private final float[] matrix = new float[16];
    private final FloatBuffer corners = floats(-1, -1, 1, -1, -1, 1, 1, 1);
    /** Where the picture goes when there are bars above and below it. */
    private final FloatBuffer part = floats(0, 0, 0, 0, 0, 0, 0, 0);
    private final FloatBuffer cut = floats(0, 0, 0, 0, 0, 0, 0, 0);

    CutOut(Relay.Headers source, Relay.CutSettings settings, Relay.VideoOut out) throws IOException {
        this.out = out;
        this.settings = settings;
        PictureSize size = PictureSize.of(source.sps, source.hevc);
        MediaFormat in = MediaFormat.createVideoFormat(source.hevc ? "video/hevc" : "video/avc", size.width, size.height);
        String name = new MediaCodecList(MediaCodecList.REGULAR_CODECS).findDecoderForFormat(in);
        if (name == null) {
            throw new IOException("This phone can't open a " + size.width + "x" + size.height + " picture");
        }
        about = size.width + "x" + size.height + " to " + settings.width + "x" + settings.height + ", " + name;
        if (source.hevc) {
            in.setByteBuffer("csd-0", StartCodes.header(source.vps, source.sps, source.pps));
        } else {
            in.setByteBuffer("csd-0", StartCodes.header(source.sps));
            in.setByteBuffer("csd-1", StartCodes.header(source.pps));
        }
        in.setInteger(MediaFormat.KEY_PRIORITY, 0);
        if (Build.VERSION.SDK_INT >= 30) {
            in.setInteger(MediaFormat.KEY_LOW_LATENCY, 1);
        }
        MediaFormat to = MediaFormat.createVideoFormat("video/avc", settings.width, settings.height);
        to.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        to.setInteger(MediaFormat.KEY_BIT_RATE, settings.bitsPerSecond);
        to.setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR);
        to.setInteger(MediaFormat.KEY_FRAME_RATE, 20);
        to.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);
        to.setInteger(MediaFormat.KEY_PRIORITY, 0);

        path = new ViewPath(size.width, size.height, settings.width, settings.height);
        dewarp = Dewarp.applies(size.width, size.height)
                ? new Dewarp(size.width, size.height, settings.width, settings.height) : null;
        scoreboard = new Scoreboard(settings.width, settings.height);
        pictureAngles[0] = (float) Math.PI;
        pictureAngles[1] = (float) (Math.PI * size.height / size.width);
        settings.path = path;
        settings.apply();
        // After the camera was lost, or for a new stream: viewers see the view as it was, not one that travels there.
        reach();
        path.jump();
        thread.start();
        handler = new Handler(thread.getLooper());
        IOException[] problem = new IOException[1];
        java.util.concurrent.CountDownLatch ready = new java.util.concurrent.CountDownLatch(1);
        handler.post(() -> {
            try {
                start(name, in, to, settings.width, settings.height);
            } catch (IOException | RuntimeException e) {
                problem[0] = new IOException("The phone's video chip refused the picture", e);
            }
            ready.countDown();
        });
        try {
            ready.await();
        } catch (InterruptedException e) {
            problem[0] = new IOException("Interrupted");
        }
        lastOut = System.nanoTime();
        lastIn = lastOut;
        if (problem[0] != null) {
            close();
            throw problem[0];
        }
    }

    private void start(String name, MediaFormat in, MediaFormat to, int width, int height) throws IOException {
        encoder = MediaCodec.createEncoderByType("video/avc");
        encoder.setCallback(new EncoderEvents(), handler);
        encoder.configure(to, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        encoderSurface = encoder.createInputSurface();
        openGraphics(width, height);
        decoderSurface = new Surface(texture);
        decoder = MediaCodec.createByCodecName(name);
        decoder.setCallback(new DecoderEvents(), handler);
        decoder.configure(in, decoderSurface, null, 0);
        encoder.start();
        decoder.start();
    }

    private void openGraphics(int width, int height) {
        display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        int[] version = new int[2];
        EGL14.eglInitialize(display, version, 0, version, 1);
        EGLConfig[] configs = new EGLConfig[1];
        EGL14.eglChooseConfig(display, new int[] {EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT, EGLExt.EGL_RECORDABLE_ANDROID, 1, EGL14.EGL_NONE},
                0, configs, 0, 1, new int[1], 0);
        context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT,
                new int[] {EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE}, 0);
        target = EGL14.eglCreateWindowSurface(display, configs[0], encoderSurface, new int[] {EGL14.EGL_NONE}, 0);
        if (!EGL14.eglMakeCurrent(display, target, target, context)) {
            throw new IllegalStateException("No graphics");
        }
        program = program(VERTEX, FRAGMENT);
        int[] id = new int[1];
        GLES20.glGenTextures(1, id, 0);
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, id[0]);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        texture = new SurfaceTexture(id[0]);
        texture.setOnFrameAvailableListener(t -> draw(), handler);
        GLES20.glViewport(0, 0, width, height);
    }

    static int program(String vertex, String fragment) {
        int program = GLES20.glCreateProgram();
        attach(program, GLES20.GL_VERTEX_SHADER, vertex);
        attach(program, GLES20.GL_FRAGMENT_SHADER, fragment);
        GLES20.glLinkProgram(program);
        int[] ok = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) {
            throw new IllegalStateException("No shader");
        }
        return program;
    }

    private static void attach(int program, int type, String text) {
        int shader = GLES20.glCreateShader(type);
        GLES20.glShaderSource(shader, text);
        GLES20.glCompileShader(shader);
        GLES20.glAttachShader(program, shader);
    }

    @Override
    public void accept(Frame frame) throws IOException {
        if (failure != null) {
            throw new IOException(failure);
        }
        long now = System.nanoTime();
        if (now - lastIn > MAX_PAUSE_MS * 1_000_000) {
            // The camera sent nothing for a while, so the chip had nothing to give either.
            lastOut = now;
        }
        lastIn = now;
        if (now - lastOut > MAX_SILENCE_MS * 1_000_000) {
            throw new IOException("The phone's video chip went silent");
        }
        handler.post(() -> {
            if (waiting.size() >= MAX_WAITING) {
                out.skipped(waiting.size());
                waiting.clear();
                needKey = true;
            }
            if (needKey && !frame.key) {
                out.skipped(1);
                return;
            }
            needKey = false;
            waiting.add(frame);
            feed();
        });
    }

    @Override
    public void rate(int bitsPerSecond) {
        handler.post(() -> {
            if (!closed) {
                android.os.Bundle change = new android.os.Bundle();
                change.putInt(MediaCodec.PARAMETER_KEY_VIDEO_BITRATE, Math.min(bitsPerSecond, settings.bitsPerSecond));
                encoder.setParameters(change);
            }
        });
    }

    @Override
    public void finish() {
        handler.post(() -> {
            lastGiven = true;
            feed();
        });
        try {
            allOut.await(3, java.util.concurrent.TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private void feed() {
        while (!closed && !waiting.isEmpty() && !freeInputs.isEmpty()) {
            Frame frame = waiting.poll();
            int index = freeInputs.poll();
            ByteBuffer buffer = decoder.getInputBuffer(index);
            byte[] data = StartCodes.fromLengths(frame.data);
            if (data.length > buffer.capacity()) {
                fail("A picture was too large for the phone's video chip");
                return;
            }
            buffer.clear();
            buffer.put(data);
            decoder.queueInputBuffer(index, 0, data.length, frame.timeMs * 1000, 0);
        }
        if (!closed && lastGiven && !decoderTold && waiting.isEmpty() && !freeInputs.isEmpty()) {
            decoderTold = true;
            decoder.queueInputBuffer(freeInputs.poll(), 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
        }
    }

    /** Hands over one picture at a time: a second one would replace the first before it is drawn. */
    private void nextPicture() {
        if (!closed && !drawing && !pictures.isEmpty()) {
            drawing = true;
            decoder.releaseOutputBuffer(pictures.poll(), true);
        }
        if (!closed && !drawing && lastOpened && !encoderTold) {
            encoderTold = true;
            encoder.signalEndOfInputStream();
        }
    }

    /** The switch and the slider for straightening also act during a stream. */
    private void reach() {
        path.reach(dewarp != null && settings.straighten ? (width, y, on) -> dewarp.middles(width, y, settings.tilt, on) : null);
    }

    private void draw() {
        if (closed) {
            return;
        }
        texture.updateTexImage();
        texture.getTransformMatrix(matrix);
        long nanos = texture.getTimestamp();
        reach();
        ViewPath.Box box = path.at(nanos / 1_000_000);
        if (settings.all) {
            drawFlat(path.whole());
        } else if (dewarp != null && settings.straighten) {
            if (!drawStraight(box)) {
                return;
            }
        } else {
            drawFlat(box);
        }
        Score.Board board = settings.score.board(nanos / 1_000_000, Score.ahead());
        if (board != null && !settings.score.refused) {
            try {
                scoreboard.draw(board);
            } catch (RuntimeException e) {
                // The stream goes on without it.
                settings.score.refused = true;
            }
        }
        EGLExt.eglPresentationTimeANDROID(display, target, nanos);
        if (!EGL14.eglSwapBuffers(display, target)) {
            fail("The phone stopped drawing");
            return;
        }
        drawing = false;
        nextPicture();
    }

    /** The corners to draw in, with black above and below when the picture ends before the view does. From -1 (top) to 1. */
    private FloatBuffer between(double top, double bottom) {
        if (top <= -1 && bottom >= 1) {
            return corners;
        }
        GLES20.glClearColor(0, 0, 0, 1);
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT);
        float high = (float) -top;
        float low = (float) -bottom;
        part.position(0);
        part.put(new float[] {-1, low, 1, low, -1, high, 1, high}).position(0);
        return part;
    }

    /** The box as it is in the camera's picture. */
    private void drawFlat(ViewPath.Box box) {
        float left = (float) box.left;
        float right = (float) box.right;
        float top = (float) (1 - Math.max(0, box.top));
        float bottom = (float) (1 - Math.min(1, box.bottom));
        double high = box.bottom - box.top;
        FloatBuffer to = between(box.top < -1e-6 ? -2 * box.top / high - 1 : -1, box.bottom > 1 + 1e-6 ? 1 - 2 * (box.bottom - 1) / high : 1);
        cut.position(0);
        cut.put(new float[] {left, bottom, right, bottom, left, top, right, top}).position(0);
        GLES20.glUseProgram(program);
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(program, "m"), 1, false, matrix, 0);
        points(program, "p", to);
        points(program, "t", cut);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
    }

    private boolean drawStraight(ViewPath.Box box) {
        if (straight == 0) {
            try {
                straight = program(STRAIGHT_VERTEX, STRAIGHT_FRAGMENT);
            } catch (IllegalStateException e) {
                fail("The phone can't straighten the picture: switch off Straighten the picture");
                return false;
            }
        }
        Dewarp.View view = dewarp.view(box, settings.tilt, path.within());
        FloatBuffer to = between(view.top, view.bottom);
        GLES20.glUseProgram(straight);
        GLES20.glUniformMatrix4fv(GLES20.glGetUniformLocation(straight, "m"), 1, false, matrix, 0);
        GLES20.glUniformMatrix3fv(GLES20.glGetUniformLocation(straight, "turn"), 1, false, view.turn, 0);
        GLES20.glUniform2f(GLES20.glGetUniformLocation(straight, "half_"), (float) view.halfX, (float) view.halfY);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(straight, "shift"), (float) view.shift);
        GLES20.glUniform1f(GLES20.glGetUniformLocation(straight, "bend"), (float) view.bend);
        // A quarter of a pixel of the view.
        GLES20.glUniform1f(GLES20.glGetUniformLocation(straight, "apart"),
                view.bend > 0 ? (float) (view.halfX / settings.width / 2) : 0);
        GLES20.glUniform2fv(GLES20.glGetUniformLocation(straight, "picture"), 1, pictureAngles, 0);
        points(straight, "p", to);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        return true;
    }

    static void points(int program, String name, FloatBuffer values) {
        int at = GLES20.glGetAttribLocation(program, name);
        GLES20.glEnableVertexAttribArray(at);
        GLES20.glVertexAttribPointer(at, 2, GLES20.GL_FLOAT, false, 0, values);
    }

    private void fail(String why) {
        failure = why;
        allOut.countDown();
    }

    private final class DecoderEvents extends MediaCodec.Callback {
        @Override
        public void onInputBufferAvailable(MediaCodec codec, int index) {
            freeInputs.add(index);
            feed();
        }

        @Override
        public void onOutputBufferAvailable(MediaCodec codec, int index, MediaCodec.BufferInfo info) {
            if (closed) {
                return;
            }
            boolean last = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
            if (last && info.size == 0) {
                codec.releaseOutputBuffer(index, false);
            } else {
                pictures.add(index);
            }
            lastOpened |= last;
            nextPicture();
        }

        @Override
        public void onError(MediaCodec codec, MediaCodec.CodecException e) {
            fail("The phone's video chip stopped opening the picture");
        }

        @Override
        public void onOutputFormatChanged(MediaCodec codec, MediaFormat format) {}
    }

    private final class EncoderEvents extends MediaCodec.Callback {
        @Override
        public void onInputBufferAvailable(MediaCodec codec, int index) {}

        @Override
        public void onOutputBufferAvailable(MediaCodec codec, int index, MediaCodec.BufferInfo info) {
            if (closed) {
                return;
            }
            if ((info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 && info.size > 0) {
                lastOut = System.nanoTime();
                byte[] data = new byte[info.size];
                ByteBuffer buffer = codec.getOutputBuffer(index);
                buffer.position(info.offset);
                buffer.get(data);
                out.video(new Frame(true, (info.flags & MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0,
                        info.presentationTimeUs / 1000, StartCodes.toLengths(data)));
            }
            codec.releaseOutputBuffer(index, false);
            if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                allOut.countDown();
            }
        }

        @Override
        public void onError(MediaCodec codec, MediaCodec.CodecException e) {
            fail("The phone's video chip stopped encoding");
        }

        @Override
        public void onOutputFormatChanged(MediaCodec codec, MediaFormat format) {
            out.setup(StartCodes.first(bytes(format.getByteBuffer("csd-0"))), StartCodes.first(bytes(format.getByteBuffer("csd-1"))));
        }
    }

    @Override
    public void close() {
        java.util.concurrent.CountDownLatch done = new java.util.concurrent.CountDownLatch(1);
        if (!handler.post(() -> {
            closed = true;
            for (MediaCodec codec : new MediaCodec[] {decoder, encoder}) {
                if (codec != null) {
                    try {
                        codec.stop();
                    } catch (IllegalStateException ignored) {
                        // It had already failed.
                    }
                    codec.release();
                }
            }
            if (texture != null) {
                texture.release();
            }
            for (Surface surface : new Surface[] {decoderSurface, encoderSurface}) {
                if (surface != null) {
                    surface.release();
                }
            }
            if (display != null) {
                EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
                if (target != null) {
                    EGL14.eglDestroySurface(display, target);
                }
                if (context != null) {
                    EGL14.eglDestroyContext(display, context);
                }
                EGL14.eglReleaseThread();
            }
            done.countDown();
        })) {
            return;
        }
        try {
            done.await(3, java.util.concurrent.TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        thread.quitSafely();
    }

    private static byte[] bytes(ByteBuffer buffer) {
        byte[] b = new byte[buffer.remaining()];
        buffer.duplicate().get(b);
        return b;
    }

    private static FloatBuffer floats(float... values) {
        FloatBuffer b = ByteBuffer.allocateDirect(values.length * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        b.put(values).position(0);
        return b;
    }
}
