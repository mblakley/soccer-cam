package org.soccercam.settingswitch;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.os.IBinder;

/** Does nothing but keep the app in memory during a game, because the password is only there. */
public final class KeepAlive extends Service {
    @Override
    public int onStartCommand(Intent intent, int flags, int id) {
        getSystemService(NotificationManager.class).createNotificationChannel(
                new NotificationChannel("ready", "Ready", NotificationManager.IMPORTANCE_LOW));
        startForeground(1, new Notification.Builder(this, "ready").setSmallIcon(R.drawable.icon).setContentTitle(getText(R.string.ready))
                .setContentIntent(PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE))
                .setOngoing(true).build());
        return START_NOT_STICKY;
    }

    /** Android ends this kind of service after some hours. The app then only loses its protection. */
    @Override
    public void onTimeout(int id, int type) {
        stopSelf();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
