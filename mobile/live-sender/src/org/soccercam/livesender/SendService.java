package org.soccercam.livesender;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.net.wifi.WifiManager;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.util.Log;

/** Keeps the relay or the phone test running while the screen is off. */
public final class SendService extends Service {
    private static final String CHANNEL = "live";
    /** Handed over in memory, so that no address with a key or password is written down by Android. */
    static volatile Job job;
    /** What viewers get when the cut-out is on: 1080p at 5 Mbps. */
    static final Relay.CutSettings VIEW = new Relay.CutSettings(1920, 1080, Relay.CutSettings.BITS_PER_SECOND);

    private PowerManager.WakeLock awake;
    private WifiManager.WifiLock wifi;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private Job running;
    private int seconds;

    /** With `split`, the camera is reached only over Wi-Fi and the stream leaves only over mobile data. */
    static Relay relay(Context context, String camera, String destination, RtspSource.Login login, boolean cut, boolean split) {
        return new Relay(camera, destination, login, cut ? (from, out) -> new CutOut(from, VIEW, out) : null,
                toCamera(context, split), split ? new PhoneRoute(context, true) : Route.ANY);
    }

    static Route toCamera(Context context, boolean split) {
        return split ? new PhoneRoute(context, false) : Route.ANY;
    }

    /** Lets the relay follow the play by itself: `small` is the camera's small stream, `field` where the field is in it. */
    static Relay following(Context context, Relay relay, String small, RtspSource.Login login, boolean split, boolean[] field) {
        relay.follower = new Scout(small, login, toCamera(context, split), SmallStream::read, field, VIEW);
        VIEW.following(true);
        return relay;
    }

    static void start(Context context, Job next) {
        job = next;
        context.startForegroundService(new Intent(context, SendService.class));
    }

    static void stop(Context context) {
        context.stopService(new Intent(context, SendService.class));
    }

    /** What the Stop button does: the last seconds still go out; asked again, it ends at once. */
    static void end(Context context) {
        Job now = job;
        if (now == null || !now.finish()) {
            stop(context);
        }
    }

    @Override
    @SuppressWarnings("deprecation")
    public int onStartCommand(Intent intent, int flags, int startId) {
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, getString(R.string.app_name), NotificationManager.IMPORTANCE_LOW));
        startForeground(1, new Notification.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.icon)
                .setContentTitle(getString(job instanceof PhoneTest ? R.string.testing : R.string.sending))
                .setContentIntent(PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                        PendingIntent.FLAG_IMMUTABLE))
                .setOngoing(true)
                .build());
        if (job == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        if (running == null) {
            awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "soccercam:live");
            awake.acquire(6 * 60 * 60 * 1000L);
            wifi = ((WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE))
                    .createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "soccercam:live");
            wifi.acquire();
            running = job;
            running.start();
            handler.post(this::log);
        }
        return START_NOT_STICKY;
    }

    private void log() {
        boolean finished = running.finished();
        if (finished || seconds++ % 5 == 0) {
            Log.i("SoccerCamLive", running.summary());
        }
        if (finished) {
            stopSelf();
            return;
        }
        handler.postDelayed(this::log, 1_000);
    }

    @Override
    public void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        if (running != null) {
            Log.i("SoccerCamLive", "stopping " + running.summary());
            running.stop();
            wifi.release();
            if (awake.isHeld()) {
                awake.release();
            }
        }
        job = null;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
