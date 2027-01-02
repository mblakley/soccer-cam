package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.provider.Settings;
import android.text.InputType;
import android.text.format.DateUtils;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import java.io.IOException;
import java.util.List;

/** Joins the travel router to the Wi-Fi of the place, so that the stream can go over it. */
public final class RouterActivity extends Activity {
    /** In the result: whether the stream should go over mobile data. */
    static final String SPLIT = "split";

    /** Never saved: typed once each time the app runs. */
    private static String adminPassword = "";
    private static final int SIGN_IN = 1;

    private interface Work {
        /** Runs off the screen's thread; what it returns then runs on it. */
        Runnable run() throws IOException;
    }

    private final Handler handler = new Handler(Looper.getMainLooper());
    /** The router's own Wi-Fi, by name, to say where the phone belongs. */
    private String own = "";
    /** The Wi-Fi that joining ended without an answer about, or empty. */
    private String unanswered = "";
    private ProgressBar spinner;
    private TextView elapsed;
    private Button wifi;
    private long since;
    private Look style;
    private PhoneRoute route;
    private Router router;
    private boolean busy;
    private TextView status;
    private TextView label;
    private EditText password;
    private View passwordRow;
    private Button login;
    /** Shown while the router is on a Wi-Fi without internet: most likely that Wi-Fi wants a sign-in on a web page. */
    private Button signIn;
    /** The Wi-Fi the router is on, or empty. */
    private String on = "";
    private Button stream;
    private Button leave;
    private Button look;
    private LinearLayout networks;

    @Override
    protected void onCreate(Bundle state) {
        Look.apply(this);
        super.onCreate(state);
        style = new Look(this);
        if (MainActivity.overLock && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
        }
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        route = new PhoneRoute(this, false);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        int gap = (int) (16 * getResources().getDisplayMetrics().density);
        list.setPadding(gap, gap, gap, gap);
        status = style.text("", 19, style.text);
        status.setPadding(0, 0, 0, gap);
        list.addView(status);
        spinner = new ProgressBar(this);
        list.addView(spinner);
        elapsed = new TextView(this);
        elapsed.setTextSize(18);
        elapsed.setGravity(android.view.Gravity.CENTER);
        list.addView(elapsed);
        wifi = button(list, R.string.router_wifi, v -> startActivity(new Intent(
                Build.VERSION.SDK_INT >= 29 ? Settings.Panel.ACTION_WIFI : Settings.ACTION_WIFI_SETTINGS)));
        label = style.text(getString(R.string.router_password), 14, style.quiet);
        list.addView(label);
        password = secret();
        password.setId(View.generateViewId());
        password.setText(adminPassword);
        label.setLabelFor(password.getId());
        passwordRow = style.add(list, style.hidden(password, R.string.secret_router), 4);
        login = button(list, R.string.router_login, v -> logIn());
        signIn = button(list, R.string.router_sign_in_page, v -> signIn());
        stream = button(list, R.string.router_stream, v -> {
            streamOver(false);
            finish();
        });
        leave = button(list, R.string.router_leave, v -> leave());
        look = button(list, R.string.router_look, v -> look());
        networks = new LinearLayout(this);
        networks.setOrientation(LinearLayout.VERTICAL);
        list.addView(networks);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(list);
        LinearLayout screen = style.column();
        screen.addView(style.title(getString(R.string.router)));
        screen.addView(scroll);
        Look.clearOfBars(screen);
        setContentView(screen);
        waiting(false);
        show(wifi, false);
        show(signIn, false);
        show(stream, false);
        show(leave, false);
        show(look, false);
        if (!adminPassword.isEmpty()) {
            logIn();
        } else {
            status.setText(R.string.router_intro);
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        handler.removeCallbacksAndMessages(null);
        if (router != null) {
            router.stop();
        }
        route.close();
    }

    /** Back from the Wi-Fi settings: asks again how joining went. */
    @Override
    protected void onResume() {
        super.onResume();
        if (!unanswered.isEmpty() && !busy) {
            logIn();
        }
    }

    /** During a stream this screen only tells how the router is doing and signs in: joining, leaving or looking around interrupts. */
    private static boolean live() {
        return SendService.job != null;
    }

    private void logIn() {
        String typed = password.getText().toString();
        if (typed.isEmpty()) {
            status.setText(R.string.router_intro);
            return;
        }
        Router next = new Router(route, route::gateway, typed);
        work(getString(R.string.router_logging_in), () -> {
            next.login();
            Router.Joined now = next.joined();
            List<String> names = next.ownNames();
            // A sign-in that was broken off left the router in its login mode.
            boolean live = live();
            boolean online = now.state == 2 && (now.loginMode && !live ? next.signedIn() : next.internet()) == Router.End.ONLINE;
            List<Router.Seen> seen = live ? List.of() : next.scan();
            return () -> {
                router = next;
                adminPassword = typed;
                own = String.join(" / ", names);
                unanswered = "";
                show(wifi, false);
                show(label, false);
                show(passwordRow, false);
                show(login, false);
                show(look, !live);
                show(leave, now.state != 0 && !live);
                show(stream, online && !live);
                on = now.state == 2 ? now.name : "";
                show(signIn, now.state == 2 && !online);
                status.setText(now.state != 2 ? getString(live ? R.string.router_live_none : R.string.router_pick)
                        : getString(online ? live ? R.string.router_live_online : R.string.router_online
                                : R.string.router_already_offline, now.name));
                if (live) {
                    networks.removeAllViews();
                    return;
                }
                list(seen);
                if (online) {
                    networks.removeAllViews();
                }
            };
        });
    }

    /** A stream may have begun while this screen was open. */
    private boolean refused() {
        if (live()) {
            status.setText(R.string.router_stop_first);
        }
        return live();
    }

    private void look() {
        if (refused()) {
            return;
        }
        work(getString(R.string.router_looking), () -> {
            List<Router.Seen> seen = router.scan();
            return () -> {
                status.setText(R.string.router_pick);
                list(seen);
            };
        });
    }

    private void list(List<Router.Seen> seen) {
        networks.removeAllViews();
        for (Router.Seen one : seen) {
            int strength = one.signal >= -60 ? R.string.router_strong : one.signal >= -72 ? R.string.router_fair : R.string.router_weak;
            Button b = button(networks, 0, v -> {
                if (one.locked) {
                    askKey(one.name);
                } else {
                    join(one.name, "");
                }
            });
            b.setText(getString(one.locked ? R.string.router_locked : R.string.router_open, one.name, getString(strength)));
        }
        if (seen.isEmpty()) {
            status.setText(R.string.router_none);
        }
    }

    private void askKey(String name) {
        EditText key = secret();
        new AlertDialog.Builder(this).setTitle(getString(R.string.router_key, name)).setView(style.hidden(key, R.string.secret_wifi))
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.router_join, (dialog, which) -> join(name, key.getText().toString()))
                .show();
    }

    private void join(String name, String key) {
        if (refused()) {
            return;
        }
        networks.removeAllViews();
        show(signIn, false);
        show(stream, false);
        show(leave, false);
        show(look, false);
        work(getString(R.string.router_asking, name), () -> {
            Router.End end = router.join(name, key, step -> runOnUiThread(() -> step(step, name)));
            return () -> {
                boolean offline = end == Router.End.SIGN_IN || end == Router.End.NO_INTERNET;
                boolean lost = end == Router.End.SILENT || end == Router.End.AWAY;
                unanswered = lost ? name : "";
                show(wifi, lost);
                show(look, true);
                show(leave, end == Router.End.ONLINE || offline || lost);
                on = offline ? name : "";
                show(signIn, offline);
                show(stream, end == Router.End.ONLINE);
                if (end != Router.End.ONLINE) {
                    streamOver(true);
                }
                int said = end == Router.End.ONLINE ? R.string.router_online
                        : end == Router.End.SIGN_IN ? R.string.router_sign_in
                        : end == Router.End.NO_INTERNET ? R.string.router_offline
                        : end == Router.End.WRONG_PASSWORD ? R.string.router_wrong_key
                        : end == Router.End.NOT_FOUND ? R.string.router_not_found
                        : end == Router.End.NO_ADDRESS ? R.string.router_no_address
                        : end == Router.End.SAME_ADDRESSES ? R.string.router_same
                        : end == Router.End.AWAY ? R.string.router_away
                        : R.string.router_silent;
                status.setText(getString(said, name, own()));
            };
        });
    }

    /** Opens the Wi-Fi's own sign-in page, over the router. */
    private void signIn() {
        String name = on;
        work(getString(R.string.portal_opening), () -> {
            List<String> pages = router.signInPages();
            String gateway = route.gateway();
            return () -> {
                networks.removeAllViews();
                startActivityForResult(PortalActivity.open(this, name, gateway, pages), SIGN_IN);
            };
        });
    }

    /** Back from the sign-in page: whether it worked is asked anew, however the page was left. */
    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        String name = on;
        if (request != SIGN_IN || router == null) {
            return;
        }
        work(getString(R.string.router_checking_again, name), () -> {
            boolean live = live();
            // During a stream the router is left in its login mode: the next visit here ends it.
            boolean online = (live ? router.internet() : router.signedIn()) == Router.End.ONLINE;
            return () -> {
                show(signIn, !online);
                show(stream, online && !live);
                if (!online && !live) {
                    streamOver(true);
                }
                status.setText(getString(!online ? R.string.router_not_signed_in
                        : live ? R.string.router_live_signed_in : R.string.router_signed_in, name));
            };
        });
    }

    private void step(Router.Step step, String name) {
        if (!busy || isDestroyed()) {
            return;
        }
        boolean away = step == Router.Step.ROUTER_GONE || step == Router.Step.OTHER_WIFI;
        show(wifi, away);
        status.setText(getString(step == Router.Step.ASKING ? R.string.router_asking
                : step == Router.Step.JOINING ? R.string.router_joining
                : step == Router.Step.CHECKING ? R.string.router_checking
                : step == Router.Step.ROUTER_GONE ? R.string.router_gone : R.string.router_elsewhere, name, own()));
    }

    private String own() {
        return own.isEmpty() ? getString(R.string.router_own) : own;
    }

    /** The spinner and the seconds, while something is being done. */
    private void waiting(boolean on) {
        handler.removeCallbacksAndMessages(null);
        show(spinner, on);
        show(elapsed, on);
        if (on) {
            since = SystemClock.elapsedRealtime();
            tick();
        }
    }

    private void tick() {
        elapsed.setText(DateUtils.formatElapsedTime((SystemClock.elapsedRealtime() - since) / 1_000));
        handler.postDelayed(this::tick, 1_000);
    }

    private void leave() {
        if (refused()) {
            return;
        }
        work(getString(R.string.router_leaving), () -> {
            router.disconnect();
            return () -> {
                streamOver(true);
                show(signIn, false);
                show(leave, false);
                show(stream, false);
                status.setText(R.string.router_left);
            };
        });
    }

    private void streamOver(boolean mobile) {
        setResult(RESULT_OK, new Intent().putExtra(SPLIT, mobile));
    }

    /** One thing at a time, with the buttons off until it is done. */
    private void work(String doing, Work what) {
        if (busy) {
            return;
        }
        busy(true);
        waiting(true);
        status.setText(doing);
        new Thread(() -> {
            Runnable then;
            try {
                then = what.run();
            } catch (IOException | RuntimeException e) {
                then = () -> status.setText(
                        e instanceof IOException ? Setup.plain(String.valueOf(e.getMessage())) : e.getClass().getSimpleName());
            }
            Runnable done = then;
            runOnUiThread(() -> {
                if (!isDestroyed()) {
                    busy(false);
                    waiting(false);
                    done.run();
                }
            });
        }, "router").start();
    }

    private void busy(boolean now) {
        busy = now;
        for (Button b : new Button[] {login, signIn, stream, leave, look}) {
            b.setEnabled(!now);
        }
        for (int i = 0; i < networks.getChildCount(); i++) {
            networks.getChildAt(i).setEnabled(!now);
        }
    }

    private EditText secret() {
        return style.input(InputType.TYPE_TEXT_VARIATION_PASSWORD);
    }

    private Button button(LinearLayout list, int text, View.OnClickListener tap) {
        Look.Kind kind = text == R.string.router_login || text == R.string.router_sign_in_page || text == R.string.router_stream ? Look.Kind.MAIN : Look.Kind.PLAIN;
        return style.add(list, style.button(text == 0 ? "" : getString(text), kind, tap), 10);
    }

    private static void show(View view, boolean shown) {
        view.setVisibility(shown ? View.VISIBLE : View.GONE);
    }
}
