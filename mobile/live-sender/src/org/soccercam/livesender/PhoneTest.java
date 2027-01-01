package org.soccercam.livesender;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

/**
 * Runs a generated clip with the camera's size through the cut-out for up to 100 minutes. Nothing is
 * sent and no camera is needed. The result is kept on the phone.
 */
final class PhoneTest implements Job {
    static final int MINUTES = 100;
    private static final long STEP_MS = 50;

    private final Context context;
    private final int seconds;
    private final TestScore score = new TestScore();
    /** Its own, so that the next stream doesn't start where the test was looking. */
    private final Relay.CutSettings view = new Relay.CutSettings(SendService.VIEW.width, SendService.VIEW.height,
            Relay.CutSettings.BITS_PER_SECOND, new Score());
    private volatile boolean stopped;
    private volatile boolean finished;
    private volatile TestScore.Stage stage = TestScore.Stage.RUNNING;
    private volatile String state = "Starting";
    private volatile String chip = "";

    /** Seconds in a "minute" are shorter only when a developer wants a quick check. */
    PhoneTest(Context context, int seconds) {
        this.context = context.getApplicationContext();
        this.seconds = seconds;
        // The score is part of what the phone has to draw.
        view.score.show(true);
    }

    static File file(Context context) {
        return new File(context.getFilesDir(), "phone-test.txt");
    }

    @Override
    public void start() {
        new Thread(this::run, "phone-test").start();
    }

    @Override
    public void stop() {
        stopped = true;
    }

    private void run() {
        CutOut cut = null;
        try {
            Relay.Headers headers = new Relay.Headers(true);
            List<Frame> clip = clip(headers);
            cut = new CutOut(headers, view, new Relay.VideoOut() {
                @Override
                public void setup(byte[] sps, byte[] pps) {}

                @Override
                public void video(Frame frame) {
                    score.out(now() - frame.timeMs);
                }

                @Override
                public void skipped(int pictures) {
                    score.skipped(pictures);
                }
            });
            chip = cut.about;
            state = "Running";
            long begin = now();
            long minute = begin;
            for (long i = 0; !stopped; i++) {
                long due = begin + i * STEP_MS;
                while (now() < due) {
                    Thread.sleep(due - now());
                }
                Frame frame = clip.get((int) (i % clip.size()));
                double way = i / 200.0;
                view.lookAt(0.5 + 0.5 * Math.sin(way), 0.5, 0.5 + 0.5 * Math.cos(way * 0.7));
                score.in();
                cut.accept(new Frame(true, frame.key, due, frame.data));
                if (now() - minute >= seconds * 1000L) {
                    close((now() - minute) / 1000.0);
                    minute = now();
                    if (minute - begin >= MINUTES * seconds * 1000L) {
                        break;
                    }
                }
            }
            state = stopped ? "Stopped by hand" : "Finished";
            stage = stopped ? TestScore.Stage.CUT_SHORT : TestScore.Stage.COMPLETE;
        } catch (IOException | RuntimeException e) {
            state = "FAIL: " + (e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage());
        } catch (InterruptedException e) {
            state = "Interrupted";
        } finally {
            if (cut != null) {
                cut.close();
            }
            if (stage == TestScore.Stage.RUNNING) {
                stage = TestScore.Stage.CUT_SHORT;
            }
            save();
            finished = true;
        }
    }

    @Override
    public boolean finished() {
        return finished;
    }

    private void close(double length) {
        Intent battery = context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int percent = battery == null ? -1 : battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
        double celsius = battery == null ? 0 : battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10.0;
        int heat = Build.VERSION.SDK_INT >= 29 ? context.getSystemService(PowerManager.class).getCurrentThermalStatus() : 0;
        score.minute(length, percent, celsius, heat);
        save();
    }

    private void save() {
        try {
            Files.write(file(context).toPath(), text().getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            state += " (the result could not be saved)";
        }
    }

    private List<Frame> clip(Relay.Headers headers) throws IOException {
        ByteArrayOutputStream all = new ByteArrayOutputStream();
        try (InputStream in = context.getAssets().open("camera.h265")) {
            byte[] part = new byte[1 << 16];
            for (int n; (n = in.read(part)) > 0; ) {
                all.write(part, 0, n);
            }
        }
        List<Frame> frames = new ArrayList<>();
        for (byte[] unit : StartCodes.split(all.toByteArray())) {
            int type = unit[0] >> 1 & 63;
            if (type == 32) {
                headers.vps = unit;
            } else if (type == 33) {
                headers.sps = unit;
            } else if (type == 34) {
                headers.pps = unit;
            } else if (type < 32) {
                // The clip is made with one unit for each picture.
                byte[] data = java.nio.ByteBuffer.allocate(unit.length + 4).putInt(unit.length).put(unit).array();
                frames.add(new Frame(true, type >= 16, 0, data));
            }
        }
        if (frames.isEmpty() || !frames.get(0).key) {
            throw new IOException("This build has no test clip");
        }
        return frames;
    }

    private static long now() {
        return System.nanoTime() / 1_000_000;
    }

    @Override
    public String summary() {
        return "test " + state + " " + chip + " " + score.text(stage).replace("\n", " | ");
    }

    @Override
    public String text() {
        return "Phone test: " + state + "\n" + Build.MANUFACTURER + " " + Build.MODEL + ", Android " + Build.VERSION.RELEASE
                + "\n" + chip + "\n\n" + score.text(stage);
    }
}
