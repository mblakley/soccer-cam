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

/**
 * One screen: "Start" at kick-off, and the app changes the camera by itself, by the clock, until "Stop". What it changes depends on the
 * occasion. When something is wrong it goes back to normal and rings.
 */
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
    private static Plan plan;
    private static int testBlockMs;
    private static final int TRY_AGAIN_MS = 15_000;
    /** After this long without the wanted value, someone should look. */
    private static final int RING_AFTER_MS = 60_000;
    /** The exposure needs a moment before a picture shows it. */
    private static final int SETTLE_MS = 5_000;
    /** Long enough to compare the profiles in the recording. */
    private static final int TRY_MS = 15_000;
    private static long lastTry;
    private static long wrongSince;
    private static Plan.Call called = Plan.Call.NONE;
    private static long lastBuzz;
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
    private Button start;
    private Button stop;
    private Button tryAll;
    private LinearLayout shots;
    private Button look;
    private TextView presses;
    private RadioGroup occasion;
    private RadioGroup half;
    private TextView clock;
    private TextView files;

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
        half = new RadioGroup(this);
        half.setOrientation(LinearLayout.HORIZONTAL);
        TextView title = new TextView(this);
        title.setText(R.string.half);
        half.addView(title);
        for (int minutes : new int[] {20, 25, 30}) {
            RadioButton choice = new RadioButton(this);
            choice.setId(100 + minutes);
            choice.setText(String.valueOf(minutes));
            choice.setTextSize(20);
            choice.setPadding(gap / 2, gap, gap, gap);
            half.addView(choice);
        }
        half.check(125);
        half.setVisibility(View.GONE);
        occasion.setOnCheckedChangeListener((group, id) -> half.setVisibility(id == Setting.PROFILE.ordinal() + 1 ? View.VISIBLE : View.GONE));
        login.addView(half);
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
        start = button(list, R.string.start, v -> start(), gap * 10);
        stop = button(list, R.string.stop, v -> stop("Stop pressed"), gap * 9);
        files = text(list, 18, gap);
        tryAll = button(list, R.string.try_all, v -> tryAll(), gap * 5);
        shots = new LinearLayout(this);
        shots.setOrientation(LinearLayout.VERTICAL);
        list.addView(shots);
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
            testBlockMs = getIntent().getIntExtra("blockSeconds", 0) * 1_000;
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
        look.setEnabled(!busy);
        login.setVisibility(ready ? View.GONE : View.VISIBLE);
        presses.setText(log.last(12));
        files.setText(last.getString("files", ""));
        files.setTextColor(last.getBoolean("filesGood", true) ? value.getCurrentTextColor() : RED);
        files.setVisibility(files.length() == 0 ? View.GONE : View.VISIBLE);
        start.setVisibility(ready ? View.VISIBLE : View.GONE);
        stop.setVisibility(ready ? View.VISIBLE : View.GONE);
        clock.setVisibility(ready ? View.VISIBLE : View.GONE);
        boolean running = plan != null && plan.running();
        tryAll.setVisibility(ready && what == Setting.PROFILE && !running ? View.VISIBLE : View.GONE);
        shots.setVisibility(running ? View.GONE : View.VISIBLE);
        if (what == null) {
            return;
        }
        tryAll.setEnabled(!busy && what.known(now));
        stop.setText(getString(running ? R.string.stop : R.string.back) + " (" + what.normal + ")");
        tick();
    }

    private static android.content.SharedPreferences prefs() {
        return app.getSharedPreferences("last", MODE_PRIVATE);
    }

    private static String current() {
        return prefs().getBoolean("cut", false) ? "" : prefs().getString("now", "");
    }

    private static void keepPlan() {
        prefs().edit().putString("plan", plan.saved()).commit();
    }

    private static void note(String text) {
        try {
            new PressLog(app.getFilesDir()).add(text);
        } catch (IOException e) {
            // The screen still shows it.
        }
    }

    private void start() {
        if (plan.running()) {
            plan.startSecondHalf(System.currentTimeMillis(), true);
            keepPlan();
            note("Second half");
            show();
            return;
        }
        plan.start(System.currentTimeMillis());
        keepPlan();
        prefs().edit().putBoolean("back", false).remove("why").commit();
        note("Start");
        // They would push the buttons off the screen after the game.
        shots.removeAllViews();
        scroll.scrollTo(0, 0);
        show();
    }

    /** Ends the plan. everySecond() then brings normal back and keeps trying until the camera has it. */
    private static void stop(String why) {
        plan.stop();
        keepPlan();
        prefs().edit().putBoolean("back", true).commit();
        lastTry = 0;
        note(why);
        if (screen != null) {
            screen.show();
        }
    }

    private static String wanted(long ms) {
        return plan.running() ? plan.wanted(ms) : prefs().getBoolean("back", false) ? what.normal : null;
    }

    private void tick() {
        long now = System.currentTimeMillis();
        boolean game = what == Setting.PROFILE && plan.running();
        start.setText(!game ? R.string.start : plan.inSecondHalf() ? plan.canStartSecondHalf(now) ? R.string.second_late : R.string.second_runs : R.string.second);
        start.setEnabled(game ? plan.canStartSecondHalf(now) : !busy && !plan.running() && what.known(current()));
        long next = plan.running() ? plan.nextChange(now) : Long.MAX_VALUE;
        long s = (next - now + 999) / 1000;
        String why = plan.running() ? "" : prefs().getString("why", "");
        clock.setTextColor(why.isEmpty() ? value.getCurrentTextColor() : RED);
        Plan.Call call = plan.call(now);
        clock.setText(!why.isEmpty() ? why : call == Plan.Call.HALF_OVER ? getString(R.string.half_over) : call == Plan.Call.TAP_NOW ? getString(R.string.tap_now) : !plan.running() ? getString(prefs().getBoolean("back", false) ? R.string.going_back : R.string.not_started)
                : next == Long.MAX_VALUE ? getString(R.string.no_more)
                : String.format(java.util.Locale.ROOT, "Running by itself. %s in %d:%02d", plan.wanted(next), s / 60, s % 60));
    }

    private static void startTicking() {
        if (!ticking) {
            ticking = true;
            MAIN.post(MainActivity::everySecond);
        }
    }

    /** Buzzes when the half is over and when the second one should start, and starts it when nobody taps. */
    private static void call(long now) {
        Plan.Call call = plan.call(now);
        if (call == Plan.Call.START_ITSELF) {
            plan.startSecondHalf(now, false);
            keepPlan();
            note("Second half, started by itself without a tap");
        } else if (call != called || call == Plan.Call.TAP_NOW && now - lastBuzz > 10_000) {
            if (call != Plan.Call.NONE) {
                lastBuzz = now;
                buzz();
                note(call == Plan.Call.HALF_OVER ? "Buzz: the half is over" : "Buzz: tap Second half");
            }
        }
        called = call;
    }

    /** Strong, for a pocket. The sound is kept for when something is wrong. */
    private static void buzz() {
        app.getSystemService(android.os.Vibrator.class).vibrate(android.os.VibrationEffect.createWaveform(
                new long[] {0, 1_200, 300, 1_200, 300, 1_200, 300, 1_200}, new int[] {0, 255, 0, 255, 0, 255, 0, 255}, -1),
                new android.media.AudioAttributes.Builder().setUsage(android.media.AudioAttributes.USAGE_ALARM).build());
    }

    /** Compares what the clock wants with what the camera last said, and sends a change when they differ. */
    private static void everySecond() {
        long now = System.currentTimeMillis();
        if (plan.over(now)) {
            stop("The plan is finished");
        }
        call(now);
        String wanted = wanted(now);
        if (wanted == null || wanted.equals(current())) {
            wrongSince = 0;
            if (wanted != null && !plan.running() && !busy) {
                prefs().edit().putBoolean("back", false).commit();
            }
        } else {
            wrongSince = wrongSince == 0 ? now : wrongSince;
            if (!busy && now - lastTry > TRY_AGAIN_MS) {
                lastTry = now;
                run("By itself: to " + what.about(wanted), wanted);
            }
            if (now - wrongSince > RING_AFTER_MS && now - wrongSince < RING_AFTER_MS + 120_000 && now - lastRing > 10_000) {
                lastRing = now;
                ring();
            }
        }
        if (screen != null) {
            screen.tick();
        }
        MAIN.postDelayed(MainActivity::everySecond, 1_000);
    }

    /** Before the game: sets every value once, shows a picture of each, and goes back to normal. The pictures are kept nowhere. */
    private void tryAll() {
        busy = true;
        shots.removeAllViews();
        show();
        verdict.setText(R.string.trying);
        note("Try all four");
        Switch on = camera;
        Camera from = eyes;
        WORK.execute(() -> {
            Switch.Result r = null;
            boolean good = true;
            for (String name : new String[] {"A", "B", "D", "C"}) {
                r = on.press(name);
                note(line(name, r));
                good = r.verdict == Switch.Verdict.DONE;
                if (!good) {
                    break;
                }
                long set = android.os.SystemClock.elapsedRealtime();
                android.os.SystemClock.sleep(SETTLE_MS);
                Bitmap shot = shot(from);
                MAIN.post(() -> {
                    if (screen != null) {
                        screen.add(name, shot);
                    }
                });
                android.os.SystemClock.sleep(Math.max(0, set + TRY_MS - android.os.SystemClock.elapsedRealtime()));
            }
            Switch.Result back = on.press(what.normal);
            note(line(what.normal, back));
            Switch.Result shown = good || back.verdict != Switch.Verdict.DONE ? back : r;
            MAIN.post(() -> {
                prefs().edit().putBoolean("back", back.verdict != Switch.Verdict.DONE).commit();
                done(app, back);
                if (shown != back && screen != null) {
                    screen.note("The try stopped: " + shown.text + "\nThe camera is back on " + what.normal + ".", RED);
                }
            });
        });
    }

    private static Bitmap shot(Camera from) {
        try {
            byte[] jpeg = from.picture();
            BitmapFactory.Options small = new BitmapFactory.Options();
            small.inJustDecodeBounds = true;
            BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, small);
            small.inJustDecodeBounds = false;
            small.inSampleSize = Math.max(1, Integer.highestOneBit(Math.max(1, small.outWidth / 1500)));
            return BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, small);
        } catch (IOException e) {
            return null;
        } finally {
            from.logout();
        }
    }

    private void add(String name, Bitmap shot) {
        text(shots, 18, 12).setText(what.about(name) + (shot == null ? "\nNo picture came." : ""));
        ImageView view = new ImageView(this);
        view.setAdjustViewBounds(true);
        view.setImageBitmap(shot);
        shots.addView(view);
        if (!name.equals(what.normal)) {
            int height = (int) (48 * getResources().getDisplayMetrics().density);
            Button[] leave = new Button[1];
            leave[0] = button(shots, R.string.leave_out, v -> {
                plan.leaveOut(name);
                keepPlan();
                note(name + (plan.isLeftOut(name) ? " is left out" : " is back in"));
                leave[0].setText(leaveText(name));
            }, height);
            leave[0].setText(leaveText(name));
            leave[0].setTextSize(18);
        }
    }

    private String leaveText(String name) {
        return plan.isLeftOut(name) ? name + " is left out. Tap to take it back in" : "Too dark or striped? Leave out " + name;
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
            boolean answered = false;
            try {
                java.time.LocalDateTime[] t = from.newest();
                answered = true;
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
            boolean known = answered;
            String said = text;
            MAIN.post(() -> {
                if (!last) {
                    MAIN.postDelayed(() -> checkFiles(since, pressed, false), 60_000);
                    return;
                }
                boolean halt = !fine && known && pressed && plan.running();
                if (halt) {
                    prefs().edit().putString("why", "STOPPED: the camera wrote no new file after a change. Just record today.").commit();
                }
                prefs().edit().putString("files", said).putBoolean("filesGood", fine).commit();
                note(said);
                if (halt) {
                    stop("Stopped: no new file");
                    ring();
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
            plan = new Plan(what, testBlockMs > 0 ? testBlockMs : Plan.blockMs(what, half.getCheckedRadioButtonId() - 100))
                    .from(today.equals(last.getString("day", "")) ? last.getString("plan", "") : "");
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

    private static void run(String text, String wanted) {
        if (busy) {
            return;
        }
        busy = true;
        if (!wanted.isEmpty()) {
            // If the phone dies now, this is what the screen says afterwards.
            prefs().edit().putBoolean("cut", true).putString("open", wanted.equals(what.normal)
                    ? "NOT restored" : "NOT changed").putString("wanted", wanted).putString("text", app.getString(R.string.cut_off)).putInt("colour", RED).commit();
        }
        if (screen != null) {
            screen.show();
        }
        PressLog log = new PressLog(app.getFilesDir());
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
            settings(on);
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
        if (plan.running() && !r.value.isEmpty() && !what.known(r.value)) {
            // Someone else changed it: leave it alone.
            plan.stop();
            keepPlan();
            note("Stopped: the camera is on " + r.value);
            prefs().edit().putString("why", "STOPPED: the camera has a setting that is not part of this test.").commit();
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
            startTicking();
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
            settings(on);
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

    /** One line with every setting, so that a recording can be matched with what the camera had. */
    private static void settings(Switch on) {
        String all = on.settings();
        if (!all.isEmpty()) {
            note(PressLog.SETTINGS + all);
        }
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
