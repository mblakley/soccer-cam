package org.soccercam.settingswitch;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.IOException;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.soccercam.livesender.PhoneRoute;
import org.soccercam.livesender.Route;

/** One screen, two buttons: sharpening 128 or 145. */
public final class MainActivity extends Activity {
    private static final int GREEN = Color.rgb(0, 110, 50);
    private static final int RED = Color.rgb(185, 20, 20);
    private static final int GREY = Color.rgb(75, 80, 88);
    private static final int WHILE_UNKNOWN_MS = 5_000;

    // These outlive the screen: the password is typed once and is only here, in memory.
    private static final ExecutorService WORK = Executors.newSingleThreadExecutor();
    private static final Handler MAIN = new Handler(Looper.getMainLooper());
    private static Switch camera;
    private static Route wifi;
    private static boolean busy;
    private static boolean ready;
    private static MainActivity screen;
    private static android.content.Context app;

    private PressLog log;
    private ScrollView scroll;
    private LinearLayout login;
    private EditText address;
    private EditText user;
    private EditText password;
    private TextView value;
    private TextView verdict;
    private Button changed;
    private Button normal;
    private Button look;
    private TextView presses;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        app = getApplicationContext();
        log = new PressLog(getFilesDir());
        int gap = (int) (12 * getResources().getDisplayMetrics().density);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        list.setPadding(gap, gap, gap, gap);
        value = text(list, 60, gap);
        value.setGravity(Gravity.CENTER);
        verdict = text(list, 22, gap);
        login = new LinearLayout(this);
        login.setOrientation(LinearLayout.VERTICAL);
        address = field(R.string.address, InputType.TYPE_TEXT_VARIATION_URI);
        user = field(R.string.user, InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        password = field(R.string.password, InputType.TYPE_TEXT_VARIATION_PASSWORD);
        password.setImeOptions(android.view.inputmethod.EditorInfo.IME_ACTION_DONE);
        password.setOnEditorActionListener((v, action, event) -> {
            look();
            return false;
        });
        address.setText(getPreferences(MODE_PRIVATE).getString("address", ""));
        user.setText("admin");
        list.addView(login);
        changed = button(list, R.string.changed, v -> press(Switch.CHANGED), gap * 9);
        normal = button(list, R.string.normal, v -> press(Switch.NORMAL), gap * 9);
        look = button(list, R.string.look, v -> look(), gap * 5);
        presses = text(list, 13, gap);
        presses.setTextIsSelectable(true);
        button(list, R.string.share, v -> share(), gap * 4);
        scroll = new ScrollView(this);
        scroll.setFocusableInTouchMode(true);
        scroll.addView(list);
        if (Build.VERSION.SDK_INT >= 30) {
            scroll.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        setContentView(scroll);
        if ((getApplicationInfo().flags & android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0 && Build.VERSION.SDK_INT >= 27
                && getIntent().getBooleanExtra("overLock", false)) {
            setShowWhenLocked(true);
        }
    }

    private TextView text(LinearLayout list, int size, int gap) {
        TextView text = new TextView(this);
        text.setTextSize(size);
        text.setPadding(gap, gap / 2, gap, gap / 2);
        list.addView(text);
        return text;
    }

    private Button button(LinearLayout list, int label, View.OnClickListener tap, int height) {
        Button button = new Button(this);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextSize(height > 200 ? 26 : 18);
        button.setOnClickListener(tap);
        list.addView(button, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, height));
        return button;
    }

    private EditText field(int label, int type) {
        TextView text = new TextView(this);
        text.setText(label);
        EditText edit = new EditText(this);
        edit.setId(View.generateViewId());
        edit.setInputType(InputType.TYPE_CLASS_TEXT | type);
        edit.setSaveEnabled(false);
        edit.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        text.setLabelFor(edit.getId());
        login.addView(text);
        login.addView(edit);
        return edit;
    }

    @Override
    protected void onResume() {
        super.onResume();
        screen = this;
        show();
    }

    @Override
    protected void onPause() {
        super.onPause();
        screen = null;
    }

    private void show() {
        var last = getSharedPreferences("last", MODE_PRIVATE);
        // A press that was cut off leaves the value unknown.
        int now = last.getBoolean("cut", false) ? 0 : last.getInt("value", 0);
        value.setText(now == 0 ? "?" : now == Switch.CHANGED ? now + " changed" : now == Switch.NORMAL ? now + " normal" : "" + now);
        verdict.setText(busy ? getString(R.string.working) : last.getString("text", getString(R.string.first)));
        verdict.setTextColor(Color.WHITE);
        verdict.setBackgroundColor(busy ? GREY : last.getInt("colour", GREY));
        changed.setEnabled(ready && !busy);
        normal.setEnabled(ready && !busy);
        look.setEnabled(!busy);
        login.setVisibility(ready ? View.GONE : View.VISIBLE);
        presses.setText(log.last(12));
    }

    /** Reads only. The first time it also takes the address and the password. */
    private void look() {
        if (!ready) {
            if (password.length() == 0) {
                note(getString(R.string.missing), GREY);
                return;
            }
            String typed = address.getText().toString().trim();
            // ":18080" searches on that port: for tests with a made-up camera.
            if (typed.isEmpty() || typed.matches(":\\d+")) {
                find(typed);
                return;
            }
            String[] host = address.getText().toString().trim().split(":");
            if (!host[0].matches("\\d+(\\.\\d+){3}")) {
                note(getString(R.string.missing), GREY);
                return;
            }
            getPreferences(MODE_PRIVATE).edit().putString("address", address.getText().toString().trim()).apply();
            if (wifi != null) {
                wifi.close();
            }
            // Only the Wi-Fi: a password for the camera must not go anywhere else. 127.0.0.1 is a made-up camera, for tests.
            wifi = host[0].equals("127.0.0.1") ? Route.ANY : new PhoneRoute(getApplicationContext(), false);
            camera = new Switch(new Camera(wifi, host[0], host.length > 1 ? Integer.parseInt(host[1]) : 80,
                    user.getText().toString().trim(), password.getText().toString(), 6_000), log, 20_000, 1_500);
        }
        run(getString(R.string.look), 0);
    }

    /** Fills in the address, then reads. */
    private void find(String port) {
        busy = true;
        show();
        verdict.setText(R.string.finding);
        WORK.execute(() -> {
            PhoneRoute route = new PhoneRoute(app, false);
            String host = null;
            String wrong = null;
            try {
                host = Camera.find(route, route.address(), port.isEmpty() ? 80 : Integer.parseInt(port.substring(1))) + port;
            } catch (IOException e) {
                wrong = e.getMessage();
            }
            route.close();
            String found = host;
            String why = wrong;
            MAIN.post(() -> {
                busy = false;
                if (screen == null) {
                    return;
                }
                screen.show();
                if (found == null) {
                    screen.note(why, RED);
                } else {
                    screen.address.setText(found);
                    screen.look();
                }
            });
        });
    }

    private void press(int wanted) {
        run((wanted == Switch.CHANGED ? "Changed" : "Normal") + " pressed", wanted);
    }

    private void run(String what, int wanted) {
        if (busy) {
            return;
        }
        busy = true;
        if (wanted != 0) {
            // If the phone dies now, this is what the screen says afterwards.
            getSharedPreferences("last", MODE_PRIVATE).edit().putBoolean("cut", true).putString("open", wanted == Switch.NORMAL
                    ? "NOT restored" : "NOT changed").putString("text", getString(R.string.cut_off)).putInt("colour", RED).commit();
        }
        show();
        Switch on = camera;
        WORK.execute(() -> {
            Switch.Result result;
            try {
                if (wanted != 0) {
                    log.add(what);
                }
                result = wanted == 0 ? on.look() : on.press(wanted);
                log.add(line(wanted, result));
            } catch (IOException | RuntimeException e) {
                result = new Switch.Result(Switch.Verdict.NOT_KNOWN, 0, "The app has a problem: " + e.getClass().getSimpleName()
                        + ". Check the camera again.", false, "", false);
            }
            Switch.Result r = result;
            MAIN.post(() -> done(app, r, wanted));
        });
    }

    private static void done(android.content.Context app, Switch.Result r, int wanted) {
        busy = false;
        var last = app.getSharedPreferences("last", MODE_PRIVATE);
        String at = LocalTime.now().format(DateTimeFormatter.ofPattern("HH:mm:ss"));
        boolean good = r.verdict == Switch.Verdict.DONE || r.verdict == Switch.Verdict.READ && (r.value == Switch.NORMAL || r.value == Switch.CHANGED);
        String open = last.getString("open", "");
        String head;
        switch (r.verdict) {
            case DONE:
                head = "DONE: sharpening " + r.value;
                break;
            case READ:
                head = "Read: sharpening " + r.value;
                break;
            case NOT_KNOWN:
                head = "NOT KNOWN YET" + (r.mayAskAgain ? ", still asking" : "");
                break;
            default:
                head = !open.isEmpty() ? open : "NOT read";
        }
        // A failed press stays on the screen until a press succeeds: only reading does not clear it.
        if (r.verdict == Switch.Verdict.DONE) {
            open = "";
        } else if (r.verdict == Switch.Verdict.READ && r.value == (open.equals("NOT changed") ? Switch.CHANGED : Switch.NORMAL)
                && !open.isEmpty()) {
            // The press was cut off or got no answer here, but the camera has the value.
            open = "";
            head = "DONE: sharpening " + r.value;
        } else if (r.verdict == Switch.Verdict.READ && !open.isEmpty()) {
            head = open + ". " + head;
            good = false;
        }
        // Without an answer the last confirmed value stays, with its time.
        int value = r.verdict == Switch.Verdict.NOT_KNOWN ? 0 : r.value != 0 ? r.value : last.getInt("value", 0);
        String since = r.value != 0 ? at : last.getString("since", "");
        String text = head + "\n" + r.text + "\n" + (r.value != 0 ? "Read from the camera at " + at
                : value != 0 ? "Tried at " + at + ". Last read: " + value + " at " + since : "Tried at " + at);
        last.edit().putBoolean("cut", value == 0 && open.length() > 0).putInt("value", value).putString("since", since).putString("text", text).putString("open", open)
                .putInt("colour", good && !r.other ? GREEN : RED).commit();
        if (!ready && r.value != 0) {
            ready = true;
            if (screen != null) {
                screen.password.setText("");
                screen.password.clearFocus();
                screen.getSystemService(android.view.inputmethod.InputMethodManager.class)
                        .hideSoftInputFromWindow(screen.password.getWindowToken(), 0);
                screen.scroll.scrollTo(0, 0);
                screen.startForegroundService(new Intent(screen, KeepAlive.class));
            }
        }
        if (screen != null) {
            screen.show();
        }
        if (r.mayAskAgain) {
            MAIN.postDelayed(MainActivity::askAgain, WHILE_UNKNOWN_MS);
        }
    }

    /** After a press without a known result: reads, and changes nothing, until the camera answers. The buttons stay usable. */
    private static void askAgain() {
        if (busy) {
            return;
        }
        Switch on = camera;
        WORK.execute(() -> {
            Switch.Result r = on.look();
            MAIN.post(() -> {
                // A press made in the meantime brings its own result.
                if (!busy && r.verdict == Switch.Verdict.NOT_KNOWN) {
                    if (r.mayAskAgain) {
                        MAIN.postDelayed(MainActivity::askAgain, WHILE_UNKNOWN_MS);
                    }
                } else if (!busy) {
                    note(r);
                    done(app, r, 0);
                }
            });
        });
    }

    private static void note(Switch.Result r) {
        try {
            new PressLog(app.getFilesDir()).add(line(0, r));
        } catch (IOException e) {
            // The screen still shows it.
        }
    }

    private static String line(int wanted, Switch.Result r) {
        return (wanted == 0 ? "Read" : wanted == Switch.CHANGED ? "Changed" : "Normal") + ": " + r.verdict + ", sharpening "
                + (r.value == 0 ? "not known" : r.value) + ". " + r.text + " " + r.times;
    }

    private void note(String text, int colour) {
        verdict.setText(text);
        verdict.setBackgroundColor(colour);
    }

    private void share() {
        startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT,
                log.all() + "\nSaved settings: " + log.load()), null));
    }
}
