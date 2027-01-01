package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.os.Build;
import android.os.Bundle;
import android.text.InputType;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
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

    private interface Work {
        /** Runs off the screen's thread; what it returns then runs on it. */
        Runnable run() throws IOException;
    }

    private PhoneRoute route;
    private Router router;
    private boolean busy;
    private TextView status;
    private TextView label;
    private EditText password;
    private Button login;
    private Button stream;
    private Button leave;
    private Button look;
    private LinearLayout networks;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        if (MainActivity.overLock && Build.VERSION.SDK_INT >= 27) {
            setShowWhenLocked(true);
        }
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        route = new PhoneRoute(this, false);
        LinearLayout list = new LinearLayout(this);
        list.setOrientation(LinearLayout.VERTICAL);
        int gap = (int) (16 * getResources().getDisplayMetrics().density);
        list.setPadding(gap, gap, gap, gap);
        status = new TextView(this);
        status.setTextSize(18);
        status.setPadding(0, 0, 0, gap);
        list.addView(status);
        label = new TextView(this);
        label.setText(R.string.router_password);
        list.addView(label);
        password = secret();
        password.setId(View.generateViewId());
        password.setText(adminPassword);
        label.setLabelFor(password.getId());
        list.addView(password);
        login = button(list, R.string.router_login, v -> logIn());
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
        if (Build.VERSION.SDK_INT >= 30) {
            scroll.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return insets;
            });
        }
        setContentView(scroll);
        show(stream, false);
        show(leave, false);
        show(look, false);
        if (SendService.job != null) {
            status.setText(R.string.router_stop_first);
            show(label, false);
            show(password, false);
            show(login, false);
        } else if (!adminPassword.isEmpty()) {
            logIn();
        } else {
            status.setText(R.string.router_intro);
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (router != null) {
            router.stop();
        }
        route.close();
    }

    private void logIn() {
        String typed = password.getText().toString();
        if (typed.isEmpty()) {
            status.setText(R.string.router_intro);
            return;
        }
        Router next = new Router(route, route::gateway, typed);
        work(R.string.router_logging_in, () -> {
            next.login();
            Router.Joined now = next.joined();
            boolean online = now.state == 2 && next.internet() == Router.End.ONLINE;
            List<Router.Seen> seen = next.scan();
            return () -> {
                router = next;
                adminPassword = typed;
                show(label, false);
                show(password, false);
                show(login, false);
                show(look, true);
                show(leave, now.state != 0);
                show(stream, online);
                status.setText(now.state != 2 ? getString(R.string.router_pick)
                        : getString(online ? R.string.router_online : R.string.router_already_offline, now.name));
                list(seen);
            };
        });
    }

    private void look() {
        work(R.string.router_looking, () -> {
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
        new AlertDialog.Builder(this).setTitle(getString(R.string.router_key, name)).setView(key)
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.router_join, (dialog, which) -> join(name, key.getText().toString()))
                .show();
    }

    private void join(String name, String key) {
        work(R.string.router_joining, () -> {
            Router.End end = router.join(name, key);
            return () -> {
                boolean on = end == Router.End.ONLINE || end == Router.End.SIGN_IN || end == Router.End.NO_INTERNET;
                show(leave, on || end == Router.End.SILENT);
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
                        : R.string.router_silent;
                status.setText(getString(said, name));
                if (end == Router.End.ONLINE) {
                    networks.removeAllViews();
                }
            };
        });
    }

    private void leave() {
        work(R.string.router_leaving, () -> {
            router.disconnect();
            return () -> {
                streamOver(true);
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
    private void work(int doing, Work what) {
        if (busy) {
            return;
        }
        busy(true);
        status.setText(doing);
        new Thread(() -> {
            Runnable then;
            try {
                then = what.run();
            } catch (IOException | RuntimeException e) {
                then = () -> status.setText(e instanceof IOException ? e.getMessage() : e.getClass().getSimpleName());
            }
            Runnable done = then;
            runOnUiThread(() -> {
                if (!isDestroyed()) {
                    busy(false);
                    done.run();
                }
            });
        }, "router").start();
    }

    private void busy(boolean now) {
        busy = now;
        for (Button b : new Button[] {login, stream, leave, look}) {
            b.setEnabled(!now);
        }
        for (int i = 0; i < networks.getChildCount(); i++) {
            networks.getChildAt(i).setEnabled(!now);
        }
    }

    private EditText secret() {
        EditText edit = new EditText(this);
        edit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        edit.setSaveEnabled(false);
        return edit;
    }

    private Button button(LinearLayout list, int text, View.OnClickListener tap) {
        Button b = new Button(this);
        if (text != 0) {
            b.setText(text);
        }
        b.setAllCaps(false);
        b.setTextSize(18);
        b.setMinHeight((int) (56 * getResources().getDisplayMetrics().density));
        b.setOnClickListener(tap);
        list.addView(b);
        return b;
    }

    private static void show(View view, boolean shown) {
        view.setVisibility(shown ? View.VISIBLE : View.GONE);
    }
}
