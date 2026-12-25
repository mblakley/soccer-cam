package org.soccercam.settingswitch;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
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
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.IOException;
import java.time.LocalTime;
import java.time.format.DateTimeFormatter;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import org.soccercam.livesender.PhoneRoute;
import org.soccercam.livesender.Route;

/** One screen, two buttons: one camera setting to its changed or its normal value. Which setting depends on the occasion. */
public final class MainActivity extends Activity {
    private static final int GREEN = Color.rgb(0, 110, 50);
    private static final int RED = Color.rgb(185, 20, 20);
    private static final int GREY = Color.rgb(75, 80, 88);
    private static final int WHILE_UNKNOWN_MS = 5_000;

    // These outlive the screen: the password is typed once and is only here, in memory.
    private static final ExecutorService WORK = Executors.newSingleThreadExecutor();
    private static final Handler MAIN = new Handler(Looper.getMainLooper());
    private static Switch camera;
    private static Camera eyes;
    private static Setting what;
    /** Only on the occasion "Game". */
    private static Game game;
    private static long lastPress;
    private static boolean ticking;
    private static long lastRing;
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
    private RadioGroup occasion;
    private Button see;
    private ImageView picture;
    private TextView clock;
    private TextView files;
    private Button kickOff;
    private Button leaveOut;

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
        occasion = new RadioGroup(this);
        for (Setting one : Setting.values()) {
            RadioButton choice = new RadioButton(this);
            choice.setId(one.ordinal() + 1);
            choice.setText(one == Setting.PROFILE ? R.string.game : R.string.outdoor);
            choice.setTextSize(20);
            choice.setPadding(gap, gap, gap, gap);
            occasion.addView(choice);
        }
        login.addView(occasion);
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
        clock = text(list, 24, gap);
        changed = button(list, R.string.changed, v -> press(true), gap * 10);
        normal = button(list, R.string.normal, v -> press(false), gap * 9);
        files = text(list, 18, gap);
        kickOff = button(list, R.string.kick_off_1, v -> kickOff(), gap * 6);
        leaveOut = button(list, R.string.leave_out, v -> leaveOut(), gap * 5);
        look = button(list, R.string.look, v -> look(), gap * 5);
        see = button(list, R.string.see, v -> see(), gap * 5);
        picture = new ImageView(this);
        picture.setAdjustViewBounds(true);
        picture.setVisibility(View.GONE);
        list.addView(picture);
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
            Game.blockMs = getIntent().getIntExtra("blockSeconds", 450) * 1_000L;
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
        String now = last.getBoolean("cut", false) ? "" : last.getString("now", "");
        // In a game the coloured line says it already.
        value.setVisibility(what == Setting.PROFILE ? View.GONE : View.VISIBLE);
        value.setText(now.isEmpty() ? "?" : what == null ? now : now.equals(what.normal) ? now + " normal" : what.known(now) ? now + " changed" : now);
        verdict.setText(busy ? getString(R.string.working) : last.getString("text", getString(R.string.first)));
        verdict.setTextColor(Color.WHITE);
        verdict.setBackgroundColor(busy ? GREY : last.getInt("colour", GREY));
        changed.setEnabled(ready && !busy);
        normal.setEnabled(ready && !busy);
        look.setEnabled(!busy);
        see.setEnabled(ready && !busy);
        login.setVisibility(ready ? View.GONE : View.VISIBLE);
        presses.setText(log.last(12));
        files.setText(last.getString("files", ""));
        files.setTextColor(last.getBoolean("filesGood", true) ? value.getCurrentTextColor() : RED);
        files.setVisibility(files.length() == 0 ? View.GONE : View.VISIBLE);
        boolean playing = ready && game != null;
        clock.setVisibility(playing ? View.VISIBLE : View.GONE);
        kickOff.setVisibility(playing && game.half() < 2 ? View.VISIBLE : View.GONE);
        leaveOut.setVisibility(playing && game.warmUp() && (what.known(now) && !now.equals(what.normal)) ? View.VISIBLE : View.GONE);
        if (what == null) {
            return;
        }
        normal.setText(getString(R.string.normal) + " (" + what.normal + ")");
        if (game == null) {
            changed.setText(getString(R.string.changed) + " (128)");
            return;
        }
        leaveOut.setText((game.isLeftOut(now) ? "Take " + now + " back in" : "Looks wrong: leave out " + now));
        tick();
    }

    private static String current() {
        var last = app.getSharedPreferences("last", MODE_PRIVATE);
        return last.getBoolean("cut", false) ? "" : last.getString("now", "");
    }

    private static void keepGame() {
        app.getSharedPreferences("last", MODE_PRIVATE).edit().putString("game", game.saved()).commit();
    }

    private void note(String text) {
        try {
            log.add(text);
        } catch (IOException e) {
            // The screen still shows it.
        }
    }

    private void kickOff() {
        game.kickOff(current(), System.currentTimeMillis());
        keepGame();
        note("Kick-off, half " + game.half());
        startTicking();
        show();
    }

    private void leaveOut() {
        game.leaveOut(current());
        keepGame();
        note(current() + (game.isLeftOut(current()) ? " is left out" : " is back in"));
        show();
    }

    /** The time to the next press, and the alarm when it is due. */
    private void tick() {
        String now = current();
        String next = game.next(now, System.currentTimeMillis());
        changed.setText(next == null ? getString(R.string.no_next) : "Next: " + what.about(next));
        changed.setEnabled(ready && !busy && next != null && what.known(now));
        kickOff.setText(game.warmUp() ? R.string.kick_off_1 : R.string.kick_off_2);
        kickOff.setEnabled(!busy && what.known(now) && game.canKickOff(now, System.currentTimeMillis()));
        long due = game.dueIn(now, System.currentTimeMillis());
        long s = Math.abs(due) / 1000;
        clock.setText(game.warmUp() ? getString(R.string.warm_up) : "Half " + game.half() + (due == Long.MAX_VALUE ? ": nothing more to press"
                : due > 0 ? String.format(java.util.Locale.ROOT, ": next press in %d:%02d", s / 60, s % 60) : ": press Next now"));
        clock.setTextColor(due <= 0 ? RED : value.getCurrentTextColor());
    }

    private static void startTicking() {
        if (!ticking) {
            ticking = true;
            MAIN.post(MainActivity::everySecond);
        }
    }

    private static void everySecond() {
        if (game == null || !ready) {
            ticking = false;
            return;
        }
        long now = System.currentTimeMillis();
        long due = game.dueIn(current(), now);
        // Every ten seconds for two minutes: it may be in a pocket.
        if (due <= 0 && due > -120_000 && now - lastRing > 10_000 && !busy) {
            lastRing = now;
            ring();
        }
        if (screen != null) {
            screen.tick();
        }
        MAIN.postDelayed(MainActivity::everySecond, 1_000);
    }

    private static void ring() {
        app.getSystemService(android.os.Vibrator.class).vibrate(android.os.VibrationEffect.createWaveform(new long[] {0, 600, 300, 600, 300, 600}, -1),
                new android.media.AudioAttributes.Builder().setUsage(android.media.AudioAttributes.USAGE_ALARM).build());
        try {
            android.media.ToneGenerator tone = new android.media.ToneGenerator(android.media.AudioManager.STREAM_ALARM, 100);
            tone.startTone(android.media.ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 2_000);
            MAIN.postDelayed(tone::release, 2_500);
        } catch (RuntimeException e) {
            // It still vibrates.
        }
    }

    /** Looks for a recorded file that ended after `since`: the only proof that the camera still writes its recording. */
    private static void checkFiles(long since, boolean pressed, boolean again) {
        Camera from = eyes;
        WORK.execute(() -> {
            if (pressed && since != lastPress) {
                return;
            }
            String text;
            boolean good = false;
            boolean over = true;
            try {
                java.time.LocalDateTime[] t = from.newest();
                java.time.LocalDateTime then = t[0].minusNanos((System.currentTimeMillis() - since) * 1_000_000);
                good = t[1] != null && t[1].isAfter(then);
                over = good || !again;
                String until = t[1] == null ? "no file in the last 10 minutes" : "newest file until " + t[1].toLocalTime().format(
                        DateTimeFormatter.ofPattern("HH:mm:ss"));
                text = good ? (pressed ? "STILL RECORDING after the press: " : "Recording: ") + until
                        : (pressed ? "NO NEW FILE since the press: " : "NO NEW FILE: ") + until;
            } catch (IOException | RuntimeException e) {
                over = !again;
                text = "Not known whether it is still recording: the camera did not answer.";
            } finally {
                from.logout();
            }
            boolean fine = good;
            boolean last = over;
            String said = text;
            MAIN.post(() -> {
                if (!last) {
                    MAIN.postDelayed(() -> checkFiles(since, pressed, false), 60_000);
                    return;
                }
                app.getSharedPreferences("last", MODE_PRIVATE).edit().putString("files", said).putBoolean("filesGood", fine).commit();
                try {
                    new PressLog(app.getFilesDir()).add(said);
                } catch (IOException e) {
                    // The screen still shows it.
                }
                if (screen != null) {
                    screen.show();
                }
            });
        });
    }

    /** Reads only. The first time it also takes the address and the password. */
    private void look() {
        if (!ready) {
            int chosen = occasion.getCheckedRadioButtonId();
            if (chosen < 1) {
                note(getString(R.string.which), GREY);
                return;
            }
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
            String[] host = typed.split(":");
            if (!typed.matches("\\d+(\\.\\d+){3}(:\\d{1,5})?")) {
                note(getString(R.string.missing), GREY);
                return;
            }
            getPreferences(MODE_PRIVATE).edit().putString("address", address.getText().toString().trim()).apply();
            if (wifi != null) {
                wifi.close();
            }
            // Only the Wi-Fi: a password for the camera must not go anywhere else. 127.0.0.1 is a made-up camera, for tests.
            wifi = host[0].equals("127.0.0.1") ? Route.ANY : new PhoneRoute(getApplicationContext(), false);
            what = Setting.values()[chosen - 1];
            var last = getSharedPreferences("last", MODE_PRIVATE);
            if (!what.name().equals(last.getString("what", what.name()))) {
                // The other occasion's last value says nothing about this one.
                last.edit().clear().commit();
            }
            String today = java.time.LocalDate.now().toString();
            game = what != Setting.PROFILE ? null : Game.from(today.equals(last.getString("day", "")) ? last.getString("game", "") : "");
            last.edit().putString("what", what.name()).putString("day", today).commit();
            int port = host.length > 1 ? Integer.parseInt(host[1]) : 80;
            String who = user.getText().toString().trim();
            camera = new Switch(what, new Camera(wifi, host[0], port, who, password.getText().toString(), 6_000), log, 20_000, 1_500);
            eyes = new Camera(wifi, host[0], port, who, password.getText().toString(), 10_000);
        }
        run(getString(R.string.look), "");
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

    /** Fetches one picture and only shows it. It is kept nowhere. */
    private void see() {
        busy = true;
        show();
        verdict.setText(R.string.seeing);
        Camera from = eyes;
        WORK.execute(() -> {
            byte[] jpeg = null;
            try {
                log.add("Picture asked for");
                jpeg = from.picture();
            } catch (IOException e) {
                // Said below.
            } finally {
                from.logout();
            }
            Bitmap shown = null;
            if (jpeg != null) {
                BitmapFactory.Options small = new BitmapFactory.Options();
                small.inJustDecodeBounds = true;
                BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, small);
                small.inJustDecodeBounds = false;
                small.inSampleSize = Math.max(1, Integer.highestOneBit(Math.max(1, small.outWidth / 1500)));
                shown = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, small);
            }
            Bitmap done = shown;
            MAIN.post(() -> {
                busy = false;
                if (screen == null) {
                    return;
                }
                screen.show();
                screen.picture.setImageBitmap(done);
                screen.picture.setVisibility(done == null ? View.GONE : View.VISIBLE);
                screen.see.setText(done == null ? screen.getString(R.string.no_picture) : screen.getString(R.string.see) + " ("
                        + LocalTime.now().format(DateTimeFormatter.ofPattern("HH:mm:ss")) + ")");
            });
        });
    }

    private void press(boolean change) {
        String now = current();
        String next = game == null ? "128" : game.next(now, System.currentTimeMillis());
        if (change && next == null) {
            return;
        }
        if (game != null && change) {
            game.pressed(now, System.currentTimeMillis());
        } else if (game != null) {
            game.normalPressed();
        }
        run((change ? game == null ? "Changed" : "Next" : "Normal") + " pressed", change ? next : what.normal);
    }

    private void run(String text, String wanted) {
        if (busy) {
            return;
        }
        busy = true;
        if (!wanted.isEmpty()) {
            // If the phone dies now, this is what the screen says afterwards.
            getSharedPreferences("last", MODE_PRIVATE).edit().putBoolean("cut", true).putString("open", wanted.equals(what.normal)
                    ? "NOT restored" : "NOT changed").putString("wanted", wanted).putString("text", getString(R.string.cut_off)).putInt("colour", RED).commit();
        }
        show();
        Switch on = camera;
        WORK.execute(() -> {
            Switch.Result result;
            try {
                if (!wanted.isEmpty()) {
                    log.add(text);
                }
                result = wanted.isEmpty() ? on.look() : on.press(wanted);
                log.add(line(wanted, result));
            } catch (IOException | RuntimeException e) {
                result = new Switch.Result(Switch.Verdict.NOT_KNOWN, "", "The app has a problem: " + e.getClass().getSimpleName()
                        + ". Check the camera again.", false, "", false);
            }
            Switch.Result r = result;
            MAIN.post(() -> done(app, r));
        });
    }

    private static void done(android.content.Context app, Switch.Result r) {
        busy = false;
        var last = app.getSharedPreferences("last", MODE_PRIVATE);
        String at = LocalTime.now().format(DateTimeFormatter.ofPattern("HH:mm:ss"));
        boolean good = r.verdict == Switch.Verdict.DONE || r.verdict == Switch.Verdict.READ && what.known(r.value);
        String open = last.getString("open", "");
        String head;
        switch (r.verdict) {
            case DONE:
                head = "DONE: " + what.title + " " + what.about(r.value);
                break;
            case READ:
                head = "Read: " + what.title + " " + what.about(r.value);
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
        } else if (r.verdict == Switch.Verdict.READ && r.value.equals(last.getString("wanted", ""))
                && !open.isEmpty()) {
            // The press was cut off or got no answer here, but the camera has the value.
            open = "";
            head = "DONE: " + what.title + " " + what.about(r.value);
        } else if (r.verdict == Switch.Verdict.READ && !open.isEmpty()) {
            head = open + ". " + head;
            good = false;
        }
        // Without an answer the last confirmed value stays, with its time.
        String value = r.verdict == Switch.Verdict.NOT_KNOWN ? "" : !r.value.isEmpty() ? r.value : last.getString("now", "");
        String since = !r.value.isEmpty() ? at : last.getString("since", "");
        String text = head + "\n" + r.text + "\n" + (!r.value.isEmpty() ? "Read from the camera at " + at
                : !value.isEmpty() ? "Tried at " + at + ". Last read: " + value + " at " + since : "Tried at " + at);
        last.edit().putBoolean("cut", value.isEmpty() && open.length() > 0).putString("now", value).putString("since", since).putString("text", text).putString("open", open)
                .putInt("colour", good && !r.other ? GREEN : RED).commit();
        if (game != null && !r.value.isEmpty()) {
            game.reached(r.value);
            keepGame();
        }
        if (r.verdict == Switch.Verdict.DONE) {
            // The camera closes a file every minute: then one that ended after the press must be there.
            long pressed = System.currentTimeMillis();
            lastPress = pressed;
            last.edit().putString("files", "Checking in a minute whether it is still recording.").putBoolean("filesGood", true).commit();
            MAIN.postDelayed(() -> checkFiles(pressed, true, true), 75_000);
        } else if (r.verdict == Switch.Verdict.READ && System.currentTimeMillis() - lastPress > 150_000) {
            checkFiles(System.currentTimeMillis() - 130_000, false, false);
        }
        if (!ready && !r.value.isEmpty()) {
            if (game != null) {
                startTicking();
            }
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
                    done(app, r);
                }
            });
        });
    }

    private static void note(Switch.Result r) {
        try {
            new PressLog(app.getFilesDir()).add(line("", r));
        } catch (IOException e) {
            // The screen still shows it.
        }
    }

    private static String line(String wanted, Switch.Result r) {
        return (wanted.isEmpty() ? "Read" : wanted.equals(what.normal) ? "Normal" : "Changed") + ": " + r.verdict + ", " + what.title + " "
                + (r.value.isEmpty() ? "not known" : what.about(r.value)) + ". " + r.text + " " + r.times;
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
