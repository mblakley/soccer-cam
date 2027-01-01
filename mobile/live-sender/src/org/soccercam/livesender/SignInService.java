package org.soccercam.livesender;

import android.app.Activity;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.net.Uri;
import android.os.IBinder;
import java.io.IOException;

/**
 * Waits for the browser to come back from signing in. A service, because Android freezes an app that is behind the browser
 * for long, and the browser would then get no answer.
 */
public final class SignInService extends Service {
    private static final String CHANNEL = "sign-in";
    /** As long as the service keeps the request waiting. */
    private static final long WAIT_MS = 10 * 60 * 1000L;
    /** The one sign-in on its way, handed over in memory: its verifier is a secret. */
    private static volatile Callback callback;
    private static volatile Ttt.SignIn pending;
    private static volatile String failed;

    static boolean waiting() {
        return callback != null;
    }

    /** Why the last sign-in did not work, or null. */
    static String failed() {
        return failed;
    }

    /** Opens the browser on the sign-in page. From a screen that is in front. */
    static void start(Activity screen) {
        failed = null;
        try {
            stopWaiting();
            Callback back = new Callback();
            pending = TttPhone.call(screen, ttt -> ttt.begin(back.redirect, android.os.Build.MODEL));
            callback = back;
            screen.startForegroundService(new Intent(screen, SignInService.class));
            screen.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(pending.url)));
        } catch (IOException | RuntimeException e) {
            stopWaiting();
            failed = screen.getString(R.string.ttt_no_browser);
        }
    }

    private static void stopWaiting() {
        Callback old = callback;
        callback = null;
        if (old != null) {
            try {
                old.close();
            } catch (IOException e) {
                // Closed either way.
            }
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel(CHANNEL, getString(R.string.ttt_sign_in), NotificationManager.IMPORTANCE_LOW));
        startForeground(2, new Notification.Builder(this, CHANNEL).setSmallIcon(R.drawable.notify)
                .setContentTitle(getString(R.string.ttt_waiting_note)).build());
        Callback back = callback;
        Ttt.SignIn one = pending;
        if (back == null || one == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        new Thread(() -> {
            String wrong = null;
            try {
                String code = back.await(one.state, "soccercamlive://signed-in", WAIT_MS);
                TttPhone.call(this, ttt -> {
                    ttt.finish(code, one.verifier, back.redirect);
                    return null;
                });
            } catch (IOException | RuntimeException e) {
                wrong = TttPhone.why(e);
            }
            // A newer sign-in may have taken its place: then this one says nothing.
            if (callback == back) {
                failed = wrong;
                stopWaiting();
                stopSelf();
            }
        }, "sign-in").start();
        return START_NOT_STICKY;
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
