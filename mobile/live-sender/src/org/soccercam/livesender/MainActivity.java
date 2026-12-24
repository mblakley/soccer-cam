package org.soccercam.livesender;

import android.app.Activity;
import android.content.Intent;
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
    private CheckBox cut;
    private CheckBox split;
    private SeekBar pan;
    private SeekBar zoom;
    private Button button;
    private Button test;
    private TextView status;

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
        cut = new CheckBox(this);
        cut.setText(R.string.cut);
        cut.setChecked(true);
        list.addView(cut);
        split = new CheckBox(this);
        split.setText(R.string.split);
        split.setChecked(true);
        list.addView(split);
        pan = slider(list, R.string.pan, 50);
        zoom = slider(list, R.string.zoom, 0);
        button = new Button(this);
        button.setOnClickListener(v -> startOrStop());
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
            scroll.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        setContentView(scroll);
        fromDeveloper(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        fromDeveloper(intent);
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
        }
        if (intent.getBooleanExtra("stop", false)) {
            SendService.stop(this);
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
        String from = intent.getStringExtra("camera");
        String to = intent.getStringExtra("destination");
        int helper = intent.getIntExtra("loginHelper", 0);
        if (from != null && to != null && helper > 0 && SendService.job == null) {
            SendService.start(this, SendService.relay(this, from, to, Logins.helper(helper), intent.getBooleanExtra("cut", false),
                    intent.getBooleanExtra("split", false)));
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
                    SendService.VIEW.lookAt(pan.getProgress() / 100.0, 0.5, zoom.getProgress() / 100.0);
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

    private void askForNotifications() {
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[] {"android.permission.POST_NOTIFICATIONS"}, 1);
        }
    }

    private void startOrStop() {
        if (SendService.job != null) {
            SendService.stop(this);
            return;
        }
        String from = Addresses.camera(camera.getText().toString().trim(), cut.isChecked());
        String to = Addresses.destination(destination.getText().toString().trim());
        if (from.isEmpty() || to.isEmpty()) {
            status.setText(R.string.missing);
            return;
        }
        askForNotifications();
        SendService.start(this, SendService.relay(this, from, to,
                Logins.password(user.getText().toString().trim(), password.getText().toString()), cut.isChecked(), split.isChecked()));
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
    }

    private void show() {
        Job job = SendService.job;
        button.setText(job == null ? R.string.start : job instanceof PhoneTest ? R.string.stop_test : R.string.stop);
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
        handler.postDelayed(this::show, 1_000);
    }
}
