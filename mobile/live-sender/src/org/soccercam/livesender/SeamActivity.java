package org.soccercam.livesender;

import android.app.Activity;
import android.content.SharedPreferences;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.BitmapRegionDecoder;
import android.graphics.Rect;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/** Lines up the camera's two pictures: the strip where they meet, large, and big buttons that move them. */
public final class SeamActivity extends Activity implements SeamWork.Screen {
    /** The camera to ask. Handed over in memory, because a password doesn't belong in an intent. */
    static final class Target {
        final String host;
        final int port;
        final String user;
        final String password;
        final boolean overWifi;

        Target(String host, int port, String user, String password, boolean overWifi) {
            this.host = host;
            this.port = port;
            this.user = user;
            this.password = password;
            this.overWifi = overWifi;
        }
    }

    static volatile Target target;
    private static final long REPEAT_MS = 200;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final List<Button> moves = new ArrayList<>();
    private Target camera;
    private SharedPreferences saved;
    private SeamView view;
    private TextView status;
    private Button before;
    private Button factory;
    private Button keep;
    private Button again;
    private SeamWork work;
    private Route route;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        camera = target;
        if (camera == null) {
            finish();
            return;
        }
        if (MainActivity.overLock && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
        }
        saved = getSharedPreferences("seam", MODE_PRIVATE);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        int gap = (int) (8 * getResources().getDisplayMetrics().density);
        text(list, R.string.seam_how, gap);
        view = new SeamView(this);
        list.addView(view, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        status = text(list, R.string.seam_connecting, gap);
        status.setTextSize(18);
        again = button(R.string.seam_again, v -> begin());
        list.addView(again);
        row(list, move(R.string.seam_up, 0, 0, 1), move(R.string.seam_down, 0, 0, -1));
        row(list, move(R.string.seam_less, 0, -1, 0), move(R.string.seam_more, 0, 1, 0));
        row(list, move(R.string.seam_nearer, -1, 0, 0), move(R.string.seam_farther, 1, 0, 0));
        before = button(R.string.seam_before, v -> work.want(work.before));
        factory = button(R.string.seam_factory, v -> work.want(work.factory()));
        keep = button(R.string.seam_keep, v -> {
            remember(null);
            finish();
        });
        row(list, before, factory, keep);
        if (Build.VERSION.SDK_INT >= 30) {
            list.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        setContentView(list);
    }

    private TextView text(LinearLayout list, int what, int gap) {
        TextView text = new TextView(this);
        text.setText(what);
        text.setTextSize(16);
        // Full contrast: this is read in the sun.
        text.setTextColor(getColor(night() ? android.R.color.white : android.R.color.black));
        text.setPadding(2 * gap, gap, 2 * gap, gap);
        list.addView(text);
        return text;
    }

    private boolean night() {
        return (getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
    }

    private Button button(int label, View.OnClickListener tap) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(18);
        b.setMinHeight((int) (60 * getResources().getDisplayMetrics().density));
        b.setOnClickListener(tap);
        return b;
    }

    /** One step per tap; held down, it goes on. */
    private Button move(int label, double distance, int x, int y) {
        Button b = button(label, v -> work.move(distance, x, y));
        b.setOnLongClickListener(v -> {
            handler.post(new Runnable() {
                @Override
                public void run() {
                    if (b.isPressed() && b.isEnabled()) {
                        work.move(distance, x, y);
                        handler.postDelayed(this, REPEAT_MS);
                    }
                }
            });
            return true;
        });
        moves.add(b);
        return b;
    }

    private void row(LinearLayout list, Button... buttons) {
        LinearLayout row = new LinearLayout(this);
        for (Button b : buttons) {
            row.addView(b, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1));
        }
        list.addView(row);
    }

    @Override
    protected void onStart() {
        super.onStart();
        if (camera != null) {
            begin();
        }
    }

    @Override
    protected void onStop() {
        super.onStop();
        end();
    }

    private void begin() {
        end();
        Route way = SendService.toCamera(this, camera.overWifi);
        route = way;
        SeamWork next = new SeamWork(new Reolink(way, camera.host, camera.port, camera.user, camera.password, 10_000),
                Seam.Values.of(saved.getString(camera.host, "")), this, 1_000);
        work = next;
        new Thread(() -> {
            next.run();
            way.close();
        }, "seam").start();
        show();
    }

    /** The worker finishes what it is doing, gives its login back and then closes its way to the camera. */
    private void end() {
        if (work != null) {
            work.stop();
        }
    }

    @Override
    public void picture(byte[] jpeg) {
        Bitmap strip;
        try {
            BitmapRegionDecoder all = BitmapRegionDecoder.newInstance(jpeg, 0, jpeg.length, false);
            int half = Math.min(all.getWidth() / 2, all.getWidth() / 12);
            BitmapFactory.Options small = new BitmapFactory.Options();
            small.inPreferredConfig = Bitmap.Config.RGB_565;
            strip = all.decodeRegion(new Rect(all.getWidth() / 2 - half, 0, all.getWidth() / 2 + half, all.getHeight()), small);
            all.recycle();
        } catch (IOException e) {
            throw new IllegalStateException(getString(R.string.seam_no_picture), e);
        }
        runOnUiThread(() -> view.show(strip));
    }

    @Override
    public void news() {
        runOnUiThread(this::show);
    }

    @Override
    public void remember(Seam.Values values) {
        saved.edit().putString(camera.host, values == null ? "" : values.text()).commit();
    }

    @Override
    public void took(String what, long ms, Seam.Values now) {
        android.util.Log.i("SoccerCamLive", "seam " + what + " took " + ms + " ms, camera has distance, sideways, up/down: " + now.text());
    }

    private void show() {
        SeamWork w = work;
        // First whether it is changing: the change may end between the two questions, and then the buttons must stay on.
        boolean changing = w.changing();
        Seam.Values now = w.now();
        boolean ready = w.state == SeamWork.State.READY && now != null;
        for (Button b : moves) {
            b.setEnabled(ready || changing);
        }
        before.setEnabled(ready && !now.equals(w.before));
        factory.setEnabled(ready && !now.equals(w.factory()));
        keep.setEnabled(ready && !changing);
        again.setVisibility(w.state == SeamWork.State.REFUSED ? View.VISIBLE : View.GONE);
        String shown = ready ? getString(R.string.seam_now, now.y, now.x, now.distance) : "";
        status.setText(changing ? getString(R.string.seam_changing) : ready ? shown
                : w.state == SeamWork.State.CONNECTING ? getString(R.string.seam_connecting)
                : w.state == SeamWork.State.LOST ? getString(R.string.seam_lost, w.wrong) : w.wrong);
    }
}
