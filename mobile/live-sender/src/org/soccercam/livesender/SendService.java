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
    /** The Team Tech Tools stream the running job sends to, or null for a pasted key. */
    private static volatile String stream;
    /** The person asked to stop: then, and only then, a stream that went live is over. */
    private static volatile boolean asked;
    /** YouTube is asked about a new stream this long after pictures first go out, then this often, this many times. */
    private static final long FIRST_ASK_MS = 15_000;
    private static final long NEXT_ASK_MS = 10_000;
    private static final long LATE_ASK_MS = 60_000;
    private static final int QUICK_ASKS = 6;
    private int asks;
    private volatile boolean confirmed;
    /** The pasted watch link that Team Tech Tools has been told about, and the number it knows this stream by. */
    private String told;
    private String pasted;
    /** When the phone first saw this stream's pictures going out. */
    private String sendingSince;
    /** What viewers get when the cut-out is on: 1080p at 5 Mbps. */
    static final Relay.CutSettings VIEW = new Relay.CutSettings(1920, 1080, Relay.CutSettings.BITS_PER_SECOND, new Score());
    private static boolean scoreRead;
    /** The camera of the running stream, for what is changed on the way: as it was typed, its login, and `split` as below. */
    static volatile String typed = "";
    static volatile RtspSource.Login login;
    static volatile boolean split;
    /** The running stream has an outline that the person set or checked for it; else it follows over the whole picture. */
    static volatile boolean outlined;
    private boolean aired;

    private PowerManager.WakeLock awake;
    private WifiManager.WifiLock wifi;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private Job running;
    private Job.Air shownAir = Job.Air.NONE;
    private int seconds;

    /**
     * With `split`, the camera is reached only over Wi-Fi and the stream leaves only over mobile data. Without it, on a Wi-Fi, the
     * camera is still reached over that Wi-Fi, and the stream goes over it too, or over mobile data when the Wi-Fi fails.
     */
    static Relay relay(Context context, String camera, String destination, RtspSource.Login login, boolean cut, boolean split) {
        Relay.silent = context.getSharedPreferences("settings", Context.MODE_PRIVATE).getBoolean("silent", false);
        Route out = split ? new PhoneRoute(context, true)
                : PhoneRoute.onWifi(context) ? new Fallback(new PhoneRoute(context, false), new PhoneRoute(context, true)) : Route.ANY;
        VIEW.all = false;
        typed = camera;
        SendService.login = login;
        SendService.split = split;
        Relay relay = new Relay(camera, destination, login, cut ? CLOSE_UP : null,
                toCamera(context, split), out);
        Score score = score(context);
        score.refused = false;
        if (!cut) {
            relay.overlay = (from, to) -> new CutOut(from, Relay.CutSettings.whole(PictureSize.of(from.sps, from.hevc), score), to);
            relay.overlayWanted = score::shown;
            relay.overlayFailed = () -> score.refused = true;
        }
        return relay;
    }

    private static final Relay.StageMaker CLOSE_UP = (from, to) -> new CutOut(from, VIEW, to);

    /** The running stream, or null. */
    static Relay live() {
        return job instanceof Relay && !job.finished() ? (Relay) job : null;
    }

    /** Whether viewers of the running stream get the close-up view and not the camera's whole picture. */
    static boolean closeUp(Relay relay) {
        return relay.makes() && !VIEW.all;
    }

    /**
     * Changes that during the stream. Once the phone makes the pictures it goes on making them, at the same size, and the change
     * shows at once. Only from a stream that is passed on does the camera have to open its large picture first.
     */
    static void closeUp(Relay relay, boolean on) {
        if (relay.makes()) {
            VIEW.all = !on;
        } else if (on) {
            VIEW.all = false;
            relay.change(Addresses.camera(typed, true), CLOSE_UP);
        }
    }

    /** Starts to follow the play during the stream. False when this camera has no small stream to look at. */
    static boolean follow(Context context, Relay relay) {
        if (relay.follower == null) {
            String small = Addresses.small(Addresses.camera(typed, true));
            if (small == null) {
                return false;
            }
            boolean[] field = Outline.whole();
            outlined = false;
            VIEW.field = Outline.bounds(field);
            relay.follow(new Scout(small, login, toCamera(context, split), SmallStream::read, field, VIEW));
        }
        VIEW.following(true);
        return true;
    }

    /** The field was marked anew during the stream. The view goes there smoothly. */
    static void outline(Relay relay, boolean[] field) {
        outlined = true;
        VIEW.field = Outline.bounds(field);
        VIEW.apply();
        Relay.Follower follower = relay.follower;
        if (follower != null) {
            follower.field(field);
        }
    }

    /** The score of the game being streamed, as it was when the app was last closed. */
    static synchronized Score score(Context context) {
        if (!scoreRead) {
            scoreRead = true;
            VIEW.score.restore(context.getSharedPreferences("score", Context.MODE_PRIVATE).getString("score", ""));
        }
        return VIEW.score;
    }

    /** Written down before going on, so that it holds even if the app is killed right after the tap. */
    static void keepScore(Context context) {
        context.getSharedPreferences("score", Context.MODE_PRIVATE).edit().putString("score", score(context).text()).commit();
    }

    static Route toCamera(Context context, boolean split) {
        return split || PhoneRoute.onWifi(context) ? new PhoneRoute(context, false) : Route.ANY;
    }

    /** Lets the relay follow the play by itself: `small` is the camera's small stream, `field` where the field is in it. */
    static Relay following(Context context, Relay relay, String small, RtspSource.Login login, boolean split, boolean[] field) {
        relay.follower = new Scout(small, login, toCamera(context, split), SmallStream::read, field, VIEW);
        VIEW.field = Outline.bounds(field);
        VIEW.following(true);
        return relay;
    }

    static void start(Context context, Job next) {
        start(context, next, null);
    }

    static void start(Context context, Job next, String tttStream) {
        stream = tttStream;
        asked = false;
        job = next;
        context.startForegroundService(new Intent(context, SendService.class));
    }

    static void stop(Context context) {
        context.stopService(new Intent(context, SendService.class));
    }

    /** What the Stop button does: the last seconds still go out; asked again, it ends at once. */
    static void end(Context context) {
        Job now = job;
        asked = true;
        if (now == null || !now.finish()) {
            stop(context);
        }
    }

    @Override
    @SuppressWarnings("deprecation")
    public int onStartCommand(Intent intent, int flags, int startId) {
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, getString(R.string.app_name), NotificationManager.IMPORTANCE_LOW));
        startForeground(1, notification(Job.Air.NONE, 0));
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

    /** With the stream live, the notification says so, in red, and counts the time. */
    private Notification notification(Job.Air air, long airMs) {
        int title = job instanceof PhoneTest ? R.string.testing : air == Job.Air.STARTING ? R.string.air_starting
                : air == Job.Air.RECONNECTING ? R.string.air_reconnecting : R.string.sending;
        Notification.Builder builder = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(R.drawable.notify)
                .setContentTitle(air == Job.Air.LIVE ? getString(R.string.air_live, "") : getString(title))
                .setContentIntent(PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
                        PendingIntent.FLAG_IMMUTABLE))
                .setOnlyAlertOnce(true)
                .setOngoing(true);
        if (air == Job.Air.LIVE) {
            builder.setColor(0xffc00000).setColorized(true).setShowWhen(true).setUsesChronometer(true)
                    .setWhen(System.currentTimeMillis() - airMs);
        }
        return builder.build();
    }

    private void log() {
        Job.Air air = running.air();
        String id = stream;
        aired |= air == Job.Air.LIVE;
        if (id != null && air == Job.Air.LIVE && asks == 0) {
            TttPhone.wentLive(this, id);
            TttPanel.wentLive();
            asks = 1;
            handler.postDelayed(() -> ask(id), FIRST_ASK_MS);
        }
        if (id == null && air == Job.Air.LIVE && !(running instanceof PhoneTest)) {
            if (sendingSince == null) {
                sendingSince = java.time.Instant.now().toString();
            }
            tellPasted();
        }
        if (air != shownAir) {
            shownAir = air;
            getSystemService(NotificationManager.class).notify(1, notification(air, running.airMs()));
        }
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

    /** Tells Team Tech Tools once YouTube says the stream is live: it starts by itself when pictures arrive. */
    private void ask(String id) {
        if (confirmed || !id.equals(stream)) {
            return;
        }
        asks++;
        android.content.Context app = getApplicationContext();
        TttPhone.WORK.execute(() -> {
            try {
                confirmed = TttPhone.tellWhenLive(app, id);
            } catch (java.io.IOException | RuntimeException e) {
                // Asked again below.
            }
        });
        handler.postDelayed(() -> ask(id), asks <= QUICK_ASKS ? NEXT_ASK_MS : LATE_ASK_MS);
    }

    /** With a pasted stream key: the watch link, if the person pasted one, once pictures are going out. */
    private void tellPasted() {
        String link = Setup.videoLink(getSharedPreferences("settings", MODE_PRIVATE).getString("watch", ""));
        if (link == null || link.equals(told) || !TttPhone.signedIn(this)) {
            return;
        }
        told = link;
        if (pasted == null) {
            pasted = java.util.UUID.randomUUID().toString();
        }
        Ttt.Game game = TttPanel.shownGame();
        TttPhone.report(this, pasted, game == null ? null : game.teamId, game == null ? null : game.gameId, link, sendingSince);
    }

    @Override
    public void onDestroy() {
        handler.removeCallbacksAndMessages(null);
        if (running != null) {
            // A pasted watch link was for this game, which is over; after a failure the same game may go on.
            if (stream == null && sendingSince != null && running.air() != Job.Air.FAILED) {
                getSharedPreferences("settings", MODE_PRIVATE).edit().putBoolean("watchDone", true).apply();
            }
            Log.i("SoccerCamLive", "stopping " + running.summary());
            running.stop();
            if (aired && !(running instanceof PhoneTest)) {
                // The outline is used up: the next stream needs a look at a new picture.
                Outline.checkedMs = 0;
                FieldView.takenMs = 0;
            }
            outlined = false;
            wifi.release();
            if (awake.isHeld()) {
                awake.release();
            }
            // Only now, with the last seconds sent. One that never went live is kept for another try.
            TttPhone.Chosen chosen = TttPhone.chosen(this);
            if (asked && chosen != null && chosen.id.equals(stream) && chosen.wentLive) {
                TttPhone.end(this);
            }
            stream = null;
        }
        asks = 0;
        confirmed = false;
        told = null;
        pasted = null;
        sendingSince = null;
        job = null;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
