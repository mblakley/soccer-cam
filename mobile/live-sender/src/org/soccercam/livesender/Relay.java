package org.soccercam.livesender;

import java.io.IOException;
import java.util.ArrayDeque;

/**
 * Passes the camera's stream on without opening it. Each side reconnects by itself. When the
 * internet is slow, a stage makes a softer picture; if that is not enough, whole seconds are left out, so the stream never falls
 * far behind.
 */
final class Relay implements Job {
    private static final long MAX_BEHIND_MS = 4_000;
    /** Every AAC block holds this many samples. */
    private static final int AAC_SAMPLES = 1024;
    private static final long MAX_AUDIO_DRIFT_MS = 150;

    /** How the camera describes its video. */
    static final class Headers {
        volatile boolean hevc;
        /** H.265 only. */
        volatile byte[] vps;
        volatile byte[] sps;
        volatile byte[] pps;

        Headers(boolean hevc) {
            this.hevc = hevc;
        }
    }

    /** Changes the camera's pictures before they are sent. */
    interface VideoStage {
        void accept(Frame frame) throws IOException;

        /** From now on make about this many bits a second. */
        default void rate(int bitsPerSecond) {}

        /** Nothing more comes: returns once every picture it was given has come out. */
        default void finish() {}

        void close();
    }

    /** Where a stage puts its finished pictures. */
    interface VideoOut {
        void setup(byte[] sps, byte[] pps);

        void video(Frame frame);

        void skipped(int pictures);
    }

    /** Makes the stage for one camera connection. */
    interface StageMaker {
        VideoStage make(Headers headers, VideoOut out) throws IOException;
    }

    /** What viewers get, and where they look. */
    static final class CutSettings {
        final int width;
        final int height;
        static final int BITS_PER_SECOND = 5_000_000;
        /** For the camera's small stream, which is encoded a second time. */
        static final int WHOLE_BITS_PER_SECOND = 3_000_000;
        final int bitsPerSecond;
        final Score score;
        volatile ViewPath path;
        /** Show a panorama as a normal camera would, and how far that camera looks down. */
        volatile boolean straighten = true;
        volatile int tilt = Dewarp.TILT;
        private volatile double x = 0.5;
        private volatile double y = 0.5;
        /** As `ViewPath.lookAt` takes it: below 0 is wider than the screen can fill. */
        private volatile double zoom;
        private volatile boolean following;
        /** Show the camera's whole picture as it is, in place of the view. The view goes on moving unseen. */
        volatile boolean all;
        /** Where the marked field is; while following, the view stays on it. */
        volatile double[] field;

        CutSettings(int width, int height, int bitsPerSecond, Score score) {
            this.width = width;
            this.height = height;
            this.bitsPerSecond = bitsPerSecond;
            this.score = score;
        }

        /** The camera's whole picture as it is, with only the score added. */
        static CutSettings whole(PictureSize size, Score score) {
            CutSettings all = new CutSettings(size.width, size.height, WHOLE_BITS_PER_SECOND, score);
            all.straighten = false;
            return all;
        }

        synchronized void lookAt(double toX, double toY, double toZoom) {
            x = toX;
            y = toY;
            zoom = toZoom;
            apply();
        }

        /**
         * Lets the follower point the view, or gives it back to the person. The person gets it exactly as it is: where it was
         * still going to does not count.
         */
        synchronized void following(boolean on) {
            ViewPath to = path;
            if (following && !on && to != null) {
                double[] here = to.here();
                x = here[0];
                y = here[1];
                zoom = here[2];
            }
            following = on;
            apply();
        }

        boolean following() {
            return following;
        }

        /** From the follower; does nothing while a person points the view. */
        synchronized void follow(double toX) {
            if (following) {
                x = toX;
                y = 0.5;
                apply();
            }
        }

        double goal() {
            return x;
        }

        double down() {
            return y;
        }

        double zoom() {
            return zoom;
        }

        /** The widest view of a camera with two lenses side by side, as a part of its picture. */
        double widest() {
            ViewPath to = path;
            return to == null ? 0.5 : to.widest;
        }

        void apply() {
            ViewPath to = path;
            if (to != null) {
                to.settle(following ? ViewPath.FOLLOW_SETTLE_MS : ViewPath.SETTLE_MS);
                to.within(following ? field : null);
                // The follower shows the widest view that fills the screen, or the wider one that the person chose. A closer one
                // is kept for later.
                to.lookAt(x, y, following ? Math.min(0, zoom) : zoom);
            }
        }
    }

    /** Points the view by itself, from another look at the same camera. */
    interface Follower {
        void start();

        /** The person has set the field's outline anew. */
        default void field(boolean[] to) {}

        void stop();

        String text();

        String summary();
    }

    /**
     * Viewers get no sound: silence goes out in place of every block from the camera. Acts at once, also during a stream.
     * The camera's own recording is not touched.
     */
    static volatile boolean silent;

    /**
     * One block of silence for a camera's AAC setup bytes: AAC-LC with one or two channels. Null for any other kind, and then
     * no sound is sent at all.
     */
    static byte[] silence(byte[] config) {
        if (config == null || config.length < 2 || (config[0] & 0xf8) >> 3 != 2) {
            return null;
        }
        int channels = (config[1] >> 3) & 15;
        return channels == 1 ? new byte[] {0x00, (byte) 0xc8, 0x00, (byte) 0x80, 0x23, (byte) 0x80}
                : channels == 2 ? new byte[] {0x21, 0x00, 0x49, (byte) 0x90, 0x02, 0x19, 0x00, 0x23, (byte) 0x80} : null;
    }

    /** With a follower, the video waits this long, so that the view knows where the play goes. */
    long lookAheadMs = 5_000;

    /** Set before start, or null: a person points the view. During a stream `follow` adds it. */
    volatile Follower follower;
    /**
     * Set before start, or null. For a stream that is passed on unchanged: puts the score on it, which means encoding it again.
     * Used from the first complete picture at which `overlayWanted` says so. If it fails the stream goes on unchanged.
     */
    StageMaker overlay;
    java.util.function.BooleanSupplier overlayWanted = () -> false;
    Runnable overlayFailed = () -> {};
    /** Where the pictures come from, and what is done with them; without a maker they are passed on unchanged. */
    private static final class Way {
        final String camera;
        final StageMaker maker;

        Way(String camera, StageMaker maker) {
            this.camera = camera;
            this.maker = maker;
        }
    }

    private volatile Way way;
    /** While a change of way has not given a picture yet: the one to go back to. */
    private volatile Way before;
    private volatile boolean changeFailed;
    /** How long everything is held back; it never gets shorter, as pictures would be lost. */
    private volatile long holding;
    /** Until then no picture goes out because of something the person changed, which is no fault. */
    private volatile long calmUntil;
    /** Opening another stream of the camera takes a few seconds. */
    private static final long CHANGE_MS = 8_000;
    private final String destination;
    private final RtspSource.Login login;
    private final Route cameraRoute;
    private final Route internetRoute;
    /** Why the stream was not started; null when both sides answered. */
    private volatile String problem;
    private volatile long firstSentMs;
    private volatile long lastPictureMs;
    /** Without a picture going out for this long, the stream is not live. */
    private static final long LIVE_MS = 3_000;
    /** After this long without getting one picture out, the connection is dead, whatever Android says. */
    long stuckMs = 6_000;
    /** When the camera's pictures arrive this much too late, the app connects to it again. That skips what is still on its way. */
    long behindMs = 15_000;
    /** How much later than the first one the newest picture arrived, by the camera's clock. */
    private volatile long lateMs;
    /** Ending in order may take this much longer than the video is held back; then it ends anyway. */
    long finishMs = 10_000;
    /** A second tap this soon is a double tap and not a second wish. */
    private static final long DOUBLE_TAP_MS = 1_000;
    private volatile long finishSince;
    private volatile boolean finishing;
    /** While finishing: everything from the camera is in the queue. */
    private volatile boolean cameraDone;
    private volatile boolean ended;
    private volatile long writingSince;
    private volatile boolean stuck;
    private volatile byte[] sps;
    private volatile byte[] pps;
    private final ArrayDeque<Frame> queue = new ArrayDeque<>();
    private volatile boolean stopped;
    private boolean needKey = true;
    private final SendRate rate = new SendRate(CutSettings.BITS_PER_SECOND);
    private volatile VideoStage making;
    private volatile RtspSource source;
    private volatile RtmpSink sink;

    volatile String cameraState = "Not started";
    volatile String internetState = "Not started";
    volatile long framesIn;
    volatile long framesSent;
    volatile long framesSkipped;
    volatile long bytesSent;
    volatile int cameraConnections;
    volatile int internetConnections;
    /** Time from a picture's arrival until it was ready to send; only with a stage. */
    volatile long slowestStageMs;

    Relay(String camera, String destination, RtspSource.Login login, StageMaker maker, Route cameraRoute, Route internetRoute) {
        this.cameraRoute = cameraRoute;
        this.internetRoute = internetRoute;
        way = new Way(camera, maker);
        this.destination = destination;
        this.login = login;
    }

    @Override
    public void start() {
        holding = follower == null ? 0 : lookAheadMs;
        new Thread(() -> {
            String wrong = check();
            if (stopped) {
                cameraState = "Stopped";
                internetState = "Stopped";
                return;
            }
            problem = wrong;
            if (wrong == null) {
                new Thread(this::readCamera, "camera").start();
                new Thread(this::sendOut, "internet").start();
                new Thread(this::watch, "watch").start();
                if (follower != null) {
                    follower.start();
                }
            }
        }, "check").start();
    }

    /** Whether the pictures are made here, and can be changed without touching the camera. */
    boolean makes() {
        return way.maker != null;
    }

    /**
     * During a stream: other pictures from the camera, and something else done with them. The connection to the internet stays. Viewers
     * see the last picture until the camera has answered; if that fails, the stream goes back to what it was.
     */
    synchronized void change(String toCamera, StageMaker toMaker) {
        if (stopped || finishing) {
            return;
        }
        changeFailed = false;
        before = way;
        calmUntil = now() + CHANGE_MS;
        way = new Way(toCamera, toMaker);
        RtspSource from = source;
        if (from != null) {
            from.close();
        }
    }

    /** True once after a change that failed. */
    synchronized boolean takeChangeFailed() {
        boolean was = changeFailed;
        changeFailed = false;
        return was;
    }

    /**
     * During a stream that had no follower. From now on everything is held back: nothing is lost, but viewers get nothing new for
     * that long, once.
     */
    synchronized void follow(Follower by) {
        if (follower != null || stopped || finishing) {
            return;
        }
        follower = by;
        calmUntil = now() + lookAheadMs + LIVE_MS;
        holding = lookAheadMs;
        by.start();
    }

    /** Tries both sides before anything is sent, so that a wrong setup shows before the game and not during it. */
    private String check() {
        cameraState = "Checking";
        internetState = "Checking";
        StringBuilder wrong = new StringBuilder();
        try (RtspSource from = new RtspSource(way.camera, login, cameraRoute)) {
            source = from;
            from.open();
            cameraState = "Ready";
        } catch (IOException | RuntimeException e) {
            cameraState = "Not ready: " + reason(e);
            wrong.append("\nCamera: ").append(reason(e));
        }
        try {
            if (!stopped) {
                RtmpSink.reach(destination, internetRoute);
                internetState = "Ready";
            }
        } catch (IOException | RuntimeException e) {
            internetState = "Not ready: " + reason(e);
            wrong.append("\nInternet: ").append(reason(e));
        }
        return wrong.length() == 0 ? null : wrong.toString();
    }

    @Override
    public boolean finished() {
        return problem != null || ended;
    }

    @Override
    public boolean finishing() {
        return finishing && !ended && !stopped;
    }

    @Override
    public boolean finish() {
        if (finishing) {
            return now() - finishSince < DOUBLE_TAP_MS;
        }
        if (stopped || framesSent == 0) {
            return false;
        }
        finishSince = now();
        finishing = true;
        RtspSource from = source;
        if (from != null) {
            from.close();
        }
        if (follower != null) {
            follower.stop();
        }
        return true;
    }

    @Override
    public void stop() {
        stopped = true;
        synchronized (queue) {
            queue.notifyAll();
        }
        RtspSource from = source;
        if (from != null) {
            from.close();
        }
        RtmpSink to = sink;
        if (to != null) {
            to.abort();
        }
        if (follower != null) {
            follower.stop();
        }
        cameraRoute.close();
        internetRoute.close();
    }

    private long holdMs() {
        return holding;
    }

    private void readCamera() {
        int failures = 0;
        while (!stopped && !finishing) {
            Way mine = way;
            cameraState = "Connecting";
            try (RtspSource from = new RtspSource(mine.camera, login, cameraRoute)) {
                source = from;
                from.open();
                cameraConnections++;
                synchronized (queue) {
                    needKey = true;
                }
                cameraState = "Receiving";
                lateMs = 0;
                if (from.headers.hevc && mine.maker == null) {
                    throw new IOException("The camera's full picture can only be sent with the cut-out on");
                }
                HoldBack hold = new HoldBack(holdMs());
                while (!stopped && !finishing && way == mine) {
                    hold.hold(holdMs());
                    for (Frame arrived : arrivals(from)) {
                        failures = 0;
                        if (arrived.video) {
                            framesIn++;
                            lateMs = now() - arrived.timeMs;
                            if (lateMs > behindMs) {
                                throw new IOException("Its picture arrived " + lateMs / 1000 + " seconds late");
                            }
                        }
                        for (Frame frame : hold.add(arrived)) {
                            pass(frame, from.headers, mine);
                        }
                    }
                    framesSkipped += from.takeLeftOut();
                }
                if (finishing && !stopped) {
                    rest(hold, from.headers, mine);
                }
            } catch (IOException | RuntimeException e) {
                cameraState = way == mine ? "Lost: " + reason(e) : "Connecting";
                goBack(mine);
            } finally {
                VideoStage stage = making;
                making = null;
                if (stage != null) {
                    stage.close();
                }
            }
            if (way == mine) {
                pause(++failures, true);
            }
        }
        cameraState = "Stopped";
        synchronized (queue) {
            cameraDone = true;
            queue.notifyAll();
        }
    }

    /** The camera went away, or the phone could not use its pictures, before a change gave the first one. */
    private synchronized void goBack(Way failed) {
        if (way == failed && before != null && !stopped && !finishing) {
            way = before;
            before = null;
            changeFailed = true;
            calmUntil = now() + CHANGE_MS;
        }
    }

    /** What the camera sent. When the person ends the stream, the camera's connection is closed, and that is no error. */
    private java.util.List<Frame> arrivals(RtspSource from) throws IOException {
        try {
            return from.read();
        } catch (IOException | RuntimeException e) {
            if (finishing) {
                return java.util.List.of();
            }
            throw e;
        }
    }

    /** One picture or sound that has waited long enough. */
    private void pass(Frame frame, Headers headers, Way mine) throws IOException {
        if (mine.maker == null && frame.video) {
            unchangedOrScored(frame, headers);
            return;
        }
        if (!frame.video) {
            add(frame);
            return;
        }
        if (making == null) {
            if (!frame.key || headers.sps == null || headers.pps == null) {
                framesSkipped++;
                return;
            }
            making = mine.maker.make(headers, new StageOut(mine));
            making.rate(rate.bitsPerSecond());
        }
        making.accept(frame);
    }

    /** Without the cut-out. The score is never worth the stream: whatever goes wrong with it, the camera's own pictures go on. */
    private void unchangedOrScored(Frame frame, Headers headers) {
        try {
            if (making == null && overlay != null && frame.key && headers.sps != null && headers.pps != null
                    && overlayWanted.getAsBoolean()) {
                making = overlay.make(headers, new StageOut(null));
                making.rate(rate.bitsPerSecond());
            }
            if (making != null) {
                making.accept(frame);
                return;
            }
        } catch (IOException | RuntimeException e) {
            VideoStage broken = making;
            making = null;
            overlay = null;
            if (broken != null) {
                broken.close();
                synchronized (queue) {
                    // Some pictures are lost with it: on from the next complete one.
                    needKey = true;
                }
            }
            overlayFailed.run();
        }
        sps = headers.sps;
        pps = headers.pps;
        add(frame);
    }

    /** The end: what is still held back goes out at its normal speed, so viewers see the last seconds too. */
    private void rest(HoldBack hold, Headers headers, Way mine) throws IOException {
        cameraState = "Finishing";
        long last = now();
        while (!stopped && !hold.isEmpty()) {
            try {
                Thread.sleep(25);
            } catch (InterruptedException e) {
                return;
            }
            long time = now();
            for (Frame frame : hold.later(time - last)) {
                pass(frame, headers, mine);
            }
            last = time;
        }
        if (making != null && !stopped) {
            making.finish();
        }
    }

    private final class StageOut implements VideoOut {
        private final Way mine;

        StageOut(Way mine) {
            this.mine = mine;
        }

        @Override
        public void setup(byte[] newSps, byte[] newPps) {
            sps = newSps;
            pps = newPps;
        }

        @Override
        public void video(Frame frame) {
            if (before != null && way == mine) {
                before = null;
            }
            slowestStageMs = Math.max(slowestStageMs, now() - frame.timeMs - holdMs());
            add(frame);
        }

        @Override
        public void skipped(int pictures) {
            synchronized (queue) {
                framesSkipped += pictures;
            }
        }
    }

    private void add(Frame frame) {
        boolean changed = false;
        if (frame.video && frame.key) {
            frame.sps = sps;
            frame.pps = pps;
        }
        synchronized (queue) {
            if (frame.video && (way.maker != null || making != null)) {
                changed = rate.update(now(), queue.isEmpty() ? 0 : frame.timeMs - queue.peekFirst().timeMs, bytesSent);
            }
        }
        VideoStage stage = making;
        if (changed && stage != null) {
            stage.rate(rate.bitsPerSecond());
        }
        synchronized (queue) {
            if (!queue.isEmpty() && frame.timeMs - queue.peekFirst().timeMs > MAX_BEHIND_MS) {
                for (Frame old : queue) {
                    framesSkipped += old.video ? 1 : 0;
                }
                queue.clear();
                needKey = true;
            }
            if (needKey && !(frame.video && frame.key)) {
                framesSkipped += frame.video ? 1 : 0;
                return;
            }
            needKey = false;
            queue.add(frame);
            queue.notifyAll();
        }
    }

    private Frame next() {
        synchronized (queue) {
            while (queue.isEmpty() && !stopped && !cameraDone) {
                try {
                    queue.wait(1_000);
                } catch (InterruptedException e) {
                    return null;
                }
            }
            return queue.poll();
        }
    }

    private boolean allSent() {
        synchronized (queue) {
            return cameraDone && queue.isEmpty();
        }
    }

    private void sendOut() {
        int failures = 0;
        while (!stopped && !allSent()) {
            // Wait for a picture first: a server may drop a sender that has nothing to send.
            Frame first = next();
            if (first == null) {
                continue;
            }
            if (!(first.video && first.key)) {
                framesSkipped += first.video ? 1 : 0;
                continue;
            }
            internetState = "Connecting";
            try (RtmpSink to = new RtmpSink(destination, internetRoute)) {
                sink = to;
                internetConnections++;
                internetState = "Sending";
                RtspSource from = source;
                byte[] sentSps = first.sps;
                byte[] sentPps = first.pps;
                byte[] sentAac = from.aacConfig;
                if (sentSps == null || sentPps == null || sentSps.length < 4) {
                    throw new IOException("The camera did not describe its video");
                }
                to.videoSetup(sentSps, sentPps, 0);
                if (sentAac != null) {
                    to.audioSetup(sentAac, 0);
                }
                long start = first.timeMs;
                long lastVideo = 0;
                double nextAudio = -1;
                double audioStep = from.aacRate > 0 ? AAC_SAMPLES * 1000.0 / from.aacRate : 0;
                long before = bytesSent;
                for (Frame frame = first; !stopped; frame = next()) {
                    if (frame == null) {
                        if (allSent()) {
                            to.finish();
                            break;
                        }
                        continue;
                    }
                    byte[] newSps = frame.sps;
                    byte[] newPps = frame.pps;
                    if (frame.video && frame.key
                            && !(java.util.Arrays.equals(sentSps, newSps) && java.util.Arrays.equals(sentPps, newPps))) {
                        sentSps = newSps;
                        sentPps = newPps;
                        to.videoSetup(sentSps, sentPps, lastVideo);
                        // Another stream of the same camera may describe its sound in another way.
                        byte[] newAac = source.aacConfig;
                        if (newAac != null && !java.util.Arrays.equals(sentAac, newAac)) {
                            sentAac = newAac;
                            to.audioSetup(sentAac, lastVideo);
                            audioStep = source.aacRate > 0 ? AAC_SAMPLES * 1000.0 / source.aacRate : 0;
                        }
                    }
                    long time = frame.timeMs - start;
                    if (frame.video) {
                        lastVideo = Math.max(lastVideo, time);
                        writingSince = now();
                        to.send(frame, lastVideo);
                        framesSent++;
                        lastPictureMs = now();
                    } else if (time >= 0) {
                        // The camera's own sound times jitter and sometimes repeat: space the blocks evenly,
                        // and go back to the camera's time only after a gap or real drift.
                        if (nextAudio < 0 || time - nextAudio > MAX_AUDIO_DRIFT_MS) {
                            nextAudio = time;
                        } else if (nextAudio - time > MAX_AUDIO_DRIFT_MS) {
                            continue;
                        }
                        // The one place sound leaves the phone, so nothing of the camera's gets past this.
                        Frame heard = frame;
                        if (silent) {
                            byte[] quiet = silence(sentAac);
                            if (quiet == null) {
                                continue;
                            }
                            heard = new Frame(false, false, frame.timeMs, quiet);
                        }
                        writingSince = now();
                        to.send(heard, Math.round(nextAudio));
                        nextAudio += audioStep;
                    }
                    writingSince = 0;
                    bytesSent = before + to.bytesSent;
                    if (firstSentMs == 0) {
                        firstSentMs = now();
                    }
                    failures = 0;
                }
            } catch (IOException | RuntimeException e) {
                internetState = "Lost: " + (stuck ? "nothing got through for " + stuckMs / 1000 + " seconds" : reason(e));
                internetRoute.lost();
            } finally {
                writingSince = 0;
                stuck = false;
            }
            if (!allSent()) {
                pause(++failures, false);
            }
        }
        internetState = "Stopped";
        ended = finishing;
    }

    /** A dead mobile connection gives no error for many minutes: writing just waits. */
    private void watch() {
        while (!stopped && !ended) {
            if (finishing && now() - finishSince > holdMs() + finishMs) {
                stop();
                ended = true;
                return;
            }
            long since = writingSince;
            RtmpSink to = sink;
            if (since != 0 && now() - since > stuckMs && to != null) {
                stuck = true;
                writingSince = 0;
                to.abort();
            }
            try {
                Thread.sleep(200);
            } catch (InterruptedException e) {
                return;
            }
        }
    }

    private static String reason(Exception e) {
        return e instanceof IOException && e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName();
    }

    private void pause(int failures, boolean camera) {
        long until = System.nanoTime() + Math.min(10_000L, 500L << Math.min(failures, 5)) * 1_000_000;
        while (!stopped && !(camera && finishing) && System.nanoTime() < until) {
            try {
                Thread.sleep(100);
            } catch (InterruptedException e) {
                return;
            }
        }
    }

    @Override
    public Air air() {
        if (problem != null) {
            return Air.FAILED;
        }
        if (stopped || ended) {
            return Air.NONE;
        }
        if (firstSentMs == 0) {
            return Air.STARTING;
        }
        return internetState.equals("Sending") && (now() - lastPictureMs < LIVE_MS || now() < calmUntil) ? Air.LIVE : Air.RECONNECTING;
    }

    @Override
    public long airMs() {
        return firstSentMs == 0 ? 0 : now() - firstSentMs;
    }

    @Override
    public Reading reading() {
        Reading now = new Reading();
        now.camera = cameraState;
        now.internet = internetState;
        now.mobile = internetRoute.mobile();
        now.slow = rate.lowered();
        now.late = cameraState.equals("Receiving") && lateMs > behindMs / 3;
        now.bytes = bytesSent;
        return now;
    }

    @Override
    public String text() {
        if (problem != null) {
            return "NOT STREAMING. Fix this, then tap Go live again:" + problem;
        }
        return (finishing() ? "Finishing: the last seconds are on their way.\n" : "") + "Camera: " + cameraState + "\nInternet: " + internetState + (internetRoute.mobile() ? " (mobile data)" : "")
                + "\nPictures sent: " + framesSent + ", left out: " + framesSkipped
                + (rate.lowered() ? "\nSlow connection: the picture is softer for now" : "")
                + (follower == null ? "" : "\n" + follower.text()) + "\n" + used(bytesSent, now() - firstSentMs);
    }

    /** What the stream has cost so far and, after a minute, what a whole game would. */
    private String used(long bytes, long ms) {
        String text = (internetRoute.mobile() ? "Mobile data used: about " : "Sent: ") + bytes / 1_000_000 + " MB";
        return firstSentMs == 0 || ms < 60_000 ? text
                : text + String.format(java.util.Locale.ROOT, " (%.1f GB in 100 minutes)", bytes / 1e9 * 6_000_000 / ms);
    }

    private static long now() {
        return System.nanoTime() / 1_000_000;
    }

    @Override
    public String summary() {
        return (problem == null ? "" : "NOT STREAMING ") + "camera=" + cameraState + " internet=" + internetState + " in=" + framesIn + " sent=" + framesSent
                + " skipped=" + framesSkipped + " kB=" + bytesSent / 1000 + " cameraConnections=" + cameraConnections
                + " internetConnections=" + internetConnections
                + " slowestStageMs=" + slowestStageMs + " lateMs=" + lateMs + " rate=" + rate.bitsPerSecond() / 1000 + (follower == null ? "" : follower.summary());
    }
}
