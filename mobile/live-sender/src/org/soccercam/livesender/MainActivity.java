package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;

/** One screen: where the camera is, where the stream goes, and Start or Stop. */
public final class MainActivity extends Activity {
    /** The last job on the screen: its result stays there when it has ended. */
    private Job shown;
    private final Handler handler = new Handler(Looper.getMainLooper());
    private EditText camera;
    private EditText user;
    private EditText password;
    private EditText destination;
    private YouTubeSection youtube;
    private CheckBox cut;
    private CheckBox split;
    private CheckBox follow;
    private CheckBox straight;
    private SeekBar tilt;
    private Button show;
    private int webPort = 80;
    /** Test builds only: show the app over the lock screen. */
    static boolean overLock;
    /** Never saved: typed once each time the app runs. */
    private static String cameraPassword = "";
    /** For this long the marks of the field are taken to be of the same game: later the camera stands somewhere else. */
    private static final long FIELD_KEPT_MS = 12 * 60 * 60 * 1000L;
    private FieldView field;
    private TextView hint;
    private volatile boolean fetching;
    private SeekBar pan;
    private SeekBar zoom;
    private Button button;
    private Button test;
    private TextView status;
    /** At the top, outside the scrolling part: whether viewers get pictures. */
    private TextView air;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        int gap = (int) (16 * getResources().getDisplayMetrics().density);
        list.setPadding(gap, gap, gap, gap);
        camera = field(list, R.string.camera, InputType.TYPE_TEXT_VARIATION_URI);
        user = field(list, R.string.user, InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        user.setText("admin");
        password = field(list, R.string.password, InputType.TYPE_TEXT_VARIATION_PASSWORD);
        destination = field(list, R.string.destination, InputType.TYPE_TEXT_VARIATION_PASSWORD);
        youtube = new YouTubeSection(this, list, address -> {
            destination.setText(address);
            keep();
        });
        Button seam = new Button(this);
        seam.setText(R.string.seam);
        seam.setOnClickListener(v -> lineUp());
        list.addView(seam);
        Button router = new Button(this);
        router.setText(R.string.router);
        router.setOnClickListener(v -> startActivityForResult(new Intent(this, RouterActivity.class), 1));
        list.addView(router);
        cut = new CheckBox(this);
        cut.setText(R.string.cut);
        cut.setChecked(true);
        list.addView(cut);
        straighten(list);
        split = new CheckBox(this);
        split.setText(R.string.split);
        split.setChecked(true);
        list.addView(split);
        follow = new CheckBox(this);
        follow.setText(R.string.follow);
        follow.setOnCheckedChangeListener((box, on) -> {
            SendService.VIEW.following(on);
            tellPoints();
        });
        list.addView(follow);
        show = new Button(this);
        show.setText(R.string.show_field);
        show.setOnClickListener(v -> withPassword(this::fetchField));
        list.addView(show);
        hint = new TextView(this);
        list.addView(hint);
        field = new FieldView(this, this::tellPoints);
        list.addView(field);
        tellPoints();
        pan = slider(list, R.string.pan, (int) Math.round(SendService.VIEW.goal() * 100));
        zoom = slider(list, R.string.zoom, (int) Math.round(SendService.VIEW.zoom() * 100));
        button = new Button(this);
        button.setOnClickListener(v -> {
            if (SendService.job != null) {
                startOrStop();
            } else {
                withPassword(this::startOrStop);
            }
        });
        list.addView(button);
        test = new Button(this);
        test.setText(R.string.test);
        test.setOnClickListener(v -> {
            askForNotifications();
            SendService.start(this, new PhoneTest(this, 60));
        });
        list.addView(test);
        status = new TextView(this);
        status.setTextIsSelectable(true);
        status.setTextSize(16);
        status.setPadding(0, gap, 0, 0);
        list.addView(status);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(list);
        if (Build.VERSION.SDK_INT >= 30) {
            // On the whole screen, so that the sign stays clear of the status bar.
            getWindow().getDecorView().findViewById(android.R.id.content).setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        air = new TextView(this);
        air.setTextSize(26);
        air.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        air.setGravity(android.view.Gravity.CENTER);
        air.setPadding(gap, gap, gap, gap);
        air.setVisibility(View.GONE);
        LinearLayout screen = new LinearLayout(this);
        screen.setOrientation(LinearLayout.VERTICAL);
        screen.addView(air);
        screen.addView(scroll, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(screen);
        restore();
        fromDeveloper(getIntent());
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        if (request == YouTubeSection.PICK) {
            youtube.picked(result, data);
        } else if (result == RESULT_OK && data != null) {
            split.setChecked(data.getBooleanExtra(RouterActivity.SPLIT, true));
        }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        fromDeveloper(intent);
    }

    /**
     * What was typed and ticked last time. The stream key is kept encrypted, see `Vault`; the camera password is not kept.
     */
    private void restore() {
        SharedPreferences saved = getSharedPreferences("settings", MODE_PRIVATE);
        camera.setText(saved.getString("camera", ""));
        user.setText(saved.getString("user", "admin"));
        password.setText(cameraPassword);
        destination.setText(new Vault(this).get(Vault.STREAM));
        cut.setChecked(saved.getBoolean("cut", true));
        split.setChecked(saved.getBoolean("split", true));
        if (FieldView.POINTS.isEmpty() && System.currentTimeMillis() - saved.getLong("marked", 0) < FIELD_KEPT_MS) {
            String[] marks = saved.getString("field", "").split(" ");
            for (int i = 0; marks.length == 2 * Outline.POINTS && i < marks.length; i += 2) {
                FieldView.POINTS.add(new double[] {Double.parseDouble(marks[i]), Double.parseDouble(marks[i + 1])});
            }
        }
        // A running stream knows better than what was saved.
        if (SendService.job != null) {
            follow.setChecked(SendService.VIEW.following());
        } else {
            straight.setChecked(saved.getBoolean("straighten", straight.isChecked()));
            tilt.setProgress(saved.getInt("tilt", tilt.getProgress()));
            pan.setProgress(saved.getInt("pan", pan.getProgress()));
            zoom.setProgress(saved.getInt("zoom", zoom.getProgress()));
            follow.setChecked(saved.getBoolean("follow", false));
        }
        tellPoints();
    }

    private void keep() {
        SharedPreferences.Editor editor = getSharedPreferences("settings", MODE_PRIVATE).edit()
                // A name and password written into the address are not kept either.
                .putString("camera", camera.getText().toString().replaceFirst("//[^/@]*@", "//"))
                .putString("user", user.getText().toString())
                .putBoolean("cut", cut.isChecked())
                .putBoolean("split", split.isChecked())
                .putBoolean("follow", follow.isChecked())
                .putInt("pan", pan.getProgress())
                .putInt("zoom", zoom.getProgress())
                .putBoolean("straighten", straight.isChecked())
                .putInt("tilt", tilt.getProgress());
        StringBuilder marks = new StringBuilder();
        for (double[] at : FieldView.points()) {
            marks.append(at[0]).append(' ').append(at[1]).append(' ');
        }
        if (!marks.toString().trim().equals(getSharedPreferences("settings", MODE_PRIVATE).getString("field", ""))) {
            editor.putString("field", marks.toString().trim()).putLong("marked", System.currentTimeMillis());
        }
        editor.apply();
        new Vault(this).put(Vault.STREAM, destination.getText().toString());
        cameraPassword = password.getText().toString();
    }

    /** Asks for the camera password when it hasn't been typed yet, then goes on. */
    private void withPassword(Runnable then) {
        if (password.length() > 0 || camera.getText().toString().contains("://")) {
            then.run();
            return;
        }
        EditText typed = new EditText(this);
        typed.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        new AlertDialog.Builder(this).setTitle(R.string.password).setView(typed).setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(android.R.string.ok, (dialog, which) -> {
                    if (typed.length() > 0) {
                        password.setText(typed.getText());
                        cameraPassword = typed.getText().toString();
                        then.run();
                    }
                }).show();
    }

    /**
     * Test builds take their settings from the developer's computer. A release build ignores them,
     * because any app on the phone could send them.
     */
    private void fromDeveloper(Intent intent) {
        if ((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) == 0) {
            return;
        }
        if (intent.getBooleanExtra("overLock", false) && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
            overLock = true;
        }
        if (intent.getBooleanExtra("stop", false)) {
            SendService.end(this);
            return;
        }
        if (intent.hasExtra("testSeconds") && SendService.job == null) {
            SendService.start(this, new PhoneTest(this, intent.getIntExtra("testSeconds", 60)));
            return;
        }
        if (intent.hasExtra("lookX")) {
            SendService.VIEW.lookAt(intent.getFloatExtra("lookX", 0.5f), intent.getFloatExtra("lookY", 0.5f),
                    intent.getFloatExtra("zoom", 0));
        }
        webPort = intent.getIntExtra("webPort", webPort);
        String from = intent.getStringExtra("camera");
        String to = intent.getStringExtra("destination");
        int helper = intent.getIntExtra("loginHelper", 0);
        String small = intent.getStringExtra("small");
        float[] outline = intent.getFloatArrayExtra("outline");
        if (small != null && outline == null && helper > 0) {
            follow.setChecked(true);
            fetchField(small, Logins.helper(helper), intent.getBooleanExtra("split", false));
            return;
        }
        if (from != null && to != null && helper > 0 && SendService.job == null) {
            boolean overWifi = intent.getBooleanExtra("split", false);
            Relay relay = SendService.relay(this, from, to, Logins.helper(helper), intent.getBooleanExtra("cut", false), overWifi);
            if (small != null) {
                double[][] points = new double[outline.length / 2][];
                for (int i = 0; i < points.length; i++) {
                    points[i] = new double[] {outline[2 * i], outline[2 * i + 1]};
                }
                follow.setChecked(true);
                SendService.following(this, relay, small, Logins.helper(helper), overWifi, Outline.field(points));
            }
            SendService.start(this, relay);
        }
    }

    private EditText field(LinearLayout list, int label, int type) {
        TextView text = new TextView(this);
        text.setText(label);
        EditText edit = new EditText(this);
        edit.setId(View.generateViewId());
        edit.setInputType(InputType.TYPE_CLASS_TEXT | type);
        edit.setSaveEnabled(false);
        text.setLabelFor(edit.getId());
        list.addView(text);
        list.addView(edit);
        return edit;
    }

    private SeekBar slider(LinearLayout list, int label, int value) {
        TextView text = new TextView(this);
        text.setText(label);
        SeekBar bar = new SeekBar(this);
        bar.setId(View.generateViewId());
        bar.setMax(100);
        bar.setProgress(value);
        bar.setSaveEnabled(false);
        text.setLabelFor(bar.getId());
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar b, int now, boolean byHand) {
                if (byHand) {
                    follow.setChecked(false);
                    byHand();
                }
            }

            @Override
            public void onStartTrackingTouch(SeekBar b) {}

            @Override
            public void onStopTrackingTouch(SeekBar b) {}
        });
        list.addView(text);
        list.addView(bar);
        return bar;
    }

    /** Whether a panorama is straightened, and how far the camera looks down. Both also act during a stream. */
    private void straighten(LinearLayout list) {
        straight = new CheckBox(this);
        straight.setText(R.string.straighten);
        straight.setChecked(SendService.VIEW.straighten);
        list.addView(straight);
        TextView text = new TextView(this);
        text.setText(getString(R.string.tilt, SendService.VIEW.tilt));
        tilt = new SeekBar(this);
        SeekBar bar = tilt;
        bar.setId(View.generateViewId());
        bar.setMax(Dewarp.MAX_TILT);
        bar.setProgress(SendService.VIEW.tilt);
        bar.setSaveEnabled(false);
        bar.setEnabled(straight.isChecked());
        text.setLabelFor(bar.getId());
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override
            public void onProgressChanged(SeekBar b, int now, boolean byHand) {
                SendService.VIEW.tilt = now;
                text.setText(getString(R.string.tilt, now));
            }

            @Override
            public void onStartTrackingTouch(SeekBar b) {}

            @Override
            public void onStopTrackingTouch(SeekBar b) {}
        });
        straight.setOnCheckedChangeListener((box, on) -> {
            SendService.VIEW.straighten = on;
            bar.setEnabled(on);
        });
        list.addView(text);
        list.addView(bar);
    }

    /** The view goes where the two sliders say. */
    private void byHand() {
        SendService.VIEW.following(false);
        SendService.VIEW.lookAt(pan.getProgress() / 100.0, 0.5, zoom.getProgress() / 100.0);
    }

    private void askForNotifications() {
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 1);
        }
    }

    private void startOrStop() {
        if (SendService.job != null) {
            SendService.end(this);
            handler.removeCallbacksAndMessages(null);
            show();
            return;
        }
        String from = Addresses.camera(camera.getText().toString().trim(), cut.isChecked());
        String to = Addresses.destination(destination.getText().toString().trim());
        if (from.isEmpty() || to.isEmpty()) {
            status.setText(R.string.missing);
            return;
        }
        boolean following = follow.isChecked() && cut.isChecked();
        if (following && Addresses.small(from) == null) {
            status.setText(R.string.no_small);
            return;
        }
        if (following && !Outline.possible(FieldView.points())) {
            status.setText(R.string.points_first);
            return;
        }
        askForNotifications();
        if (!following) {
            byHand();
        }
        Relay relay = SendService.relay(this, from, to, login(), cut.isChecked(), split.isChecked());
        SendService.start(this, following ? SendService.following(this, relay, Addresses.small(from), login(), split.isChecked(),
                Outline.field(FieldView.points())) : relay);
    }

    private void lineUp() {
        String host = Addresses.host(camera.getText().toString().trim());
        if (!host.isEmpty() && password.length() == 0) {
            withPassword(this::lineUp);
            return;
        }
        if (host.isEmpty() || password.length() == 0) {
            status.setText(R.string.seam_missing);
            return;
        }
        SeamActivity.target = new SeamActivity.Target(host, webPort, user.getText().toString().trim(), password.getText().toString(),
                split.isChecked());
        startActivity(new Intent(this, SeamActivity.class));
    }

    private RtspSource.Login login() {
        return Logins.password(user.getText().toString().trim(), password.getText().toString());
    }

    /** Gets one picture from the camera's small stream, to tap the field on. */
    private void fetchField() {
        String from = Addresses.small(Addresses.camera(camera.getText().toString().trim(), true));
        if (from == null) {
            hint.setText(R.string.no_small);
            return;
        }
        fetchField(from, login(), split.isChecked());
    }

    private void fetchField(String from, RtspSource.Login login, boolean overWifi) {
        if (fetching) {
            return;
        }
        fetching = true;
        hint.setText(R.string.fetching);
        new Thread(() -> {
            Route route = SendService.toCamera(this, overWifi);
            String[] wrong = new String[1];
            try {
                SmallStream.read(new RtspSource(from, login, route), new Scout.Pictures() {
                    @Override
                    public boolean wanted(long timeMs) {
                        return true;
                    }

                    @Override
                    public boolean picture(java.nio.ByteBuffer brightness, int stride, int width, int height, long timeMs) {
                        byte[] grey = Shrink.grey(brightness, stride, width, height, width, height);
                        int[] colors = new int[grey.length];
                        for (int i = 0; i < colors.length; i++) {
                            colors[i] = 0xff000000 | (grey[i] & 255) * 0x010101;
                        }
                        FieldView.picture = android.graphics.Bitmap.createBitmap(colors, width, height, android.graphics.Bitmap.Config.ARGB_8888);
                        return false;
                    }
                });
            } catch (java.io.IOException | RuntimeException e) {
                wrong[0] = getString(R.string.no_picture, e.getMessage());
            }
            route.close();
            fetching = false;
            runOnUiThread(() -> {
                FieldView.POINTS.clear();
                field.requestLayout();
                field.invalidate();
                tellPoints();
                if (wrong[0] != null) {
                    hint.setText(wrong[0]);
                }
            });
        }, "field picture").start();
    }

    /** Which point comes next, or that the field is ready. */
    private void tellPoints() {
        int shown = follow.isChecked() ? View.VISIBLE : View.GONE;
        for (View part : new View[] {show, hint, field}) {
            part.setVisibility(shown);
        }
        int next = FieldView.POINTS.size();
        hint.setText(FieldView.picture == null
                ? getString(Outline.possible(FieldView.points()) ? R.string.field_kept : R.string.point_the_camera)
                : next < Outline.POINTS ? getString(R.string.tap_next, next + 1, getResources().getStringArray(R.array.field_points)[next])
                : getString(Outline.possible(FieldView.points()) ? R.string.field_ready : R.string.field_wrong));
    }

    @Override
    protected void onResume() {
        super.onResume();
        handler.post(this::show);
    }

    @Override
    protected void onPause() {
        super.onPause();
        handler.removeCallbacksAndMessages(null);
        keep();
    }

    private void show() {
        Job job = SendService.job;
        button.setText(job == null ? R.string.start : job instanceof PhoneTest ? R.string.stop_test
                : job.finishing() ? R.string.finishing : R.string.stop);
        test.setEnabled(job == null);
        if (job != null) {
            shown = job;
            status.setText(job.text());
        } else if (shown != null) {
            status.setText(shown.text());
        } else if (status.length() == 0 && PhoneTest.file(this).exists()) {
            try {
                status.setText(new String(java.nio.file.Files.readAllBytes(PhoneTest.file(this).toPath()),
                        java.nio.charset.StandardCharsets.UTF_8));
            } catch (java.io.IOException e) {
                status.setText(R.string.unreadable);
            }
        }
        onAir(job != null ? job : shown);
        handler.postDelayed(this::show, 1_000);
    }

    private void onAir(Job job) {
        Job.Air now = job == null ? Job.Air.NONE : job.air();
        air.setVisibility(now == Job.Air.NONE ? View.GONE : View.VISIBLE);
        if (now == Job.Air.NONE) {
            return;
        }
        long seconds = job.airMs() / 1_000;
        air.setText(now == Job.Air.LIVE ? getString(R.string.air_live, android.text.format.DateUtils.formatElapsedTime(seconds))
                : getString(now == Job.Air.STARTING ? R.string.air_starting
                        : now == Job.Air.RECONNECTING ? R.string.air_reconnecting : R.string.air_failed));
        air.setBackgroundColor(now == Job.Air.LIVE ? 0xffc00000 : now == Job.Air.FAILED ? 0xff303030 : 0xffffb300);
        air.setTextColor(now == Job.Air.LIVE || now == Job.Air.FAILED ? 0xffffffff : 0xff000000);
    }
}
