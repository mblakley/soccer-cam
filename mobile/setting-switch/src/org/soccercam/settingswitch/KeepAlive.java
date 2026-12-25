package org.soccercam.settingswitch;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.os.IBinder;

/** Keeps the app in memory during a game, because the password is only there, and the phone awake enough to send the changes on time. */
public final class KeepAlive extends Service {
    private android.os.PowerManager.WakeLock awake;
    private android.net.wifi.WifiManager.WifiLock wifi;

    @Override
    public int onStartCommand(Intent intent, int flags, int id) {
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel("ready", "Ready", NotificationManager.IMPORTANCE_LOW));
        startForeground(1, new Notification.Builder(this, "ready").setSmallIcon(R.drawable.icon).setContentTitle(getText(R.string.ready))
                .setContentIntent(PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE))
                .setOngoing(true).build());
        if (awake == null) {
            awake = getSystemService(android.os.PowerManager.class).newWakeLock(android.os.PowerManager.PARTIAL_WAKE_LOCK, "cameratest:alarm");
            awake.acquire(4 * 60 * 60 * 1000L);
            wifi = ((android.net.wifi.WifiManager) getApplicationContext().getSystemService(WIFI_SERVICE))
                    .createWifiLock(android.net.wifi.WifiManager.WIFI_MODE_FULL_HIGH_PERF, "cameratest:wifi");
            wifi.acquire();
        }
        return START_NOT_STICKY;
    }

    /** Android ends this kind of service after some hours. The app then only loses its protection. */
    @Override
    public void onTimeout(int id, int type) {
        stopSelf();
    }

    @Override
    public void onDestroy() {
        if (awake != null && awake.isHeld()) {
            awake.release();
        }
        if (wifi != null && wifi.isHeld()) {
            wifi.release();
        }
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
