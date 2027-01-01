package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Build;
import android.provider.Settings;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * "Find camera" on the Camera card: looks for cameras on the phone's Wi-Fi, takes the one that is tapped, asks its password and
 * learns its name. The name, make, serial and address are kept to know the camera again; the password is not.
 */
final class FindCamera {
    /** What the screen does with a camera that was chosen. */
    interface Chosen {
        /** Its address, and the password that was typed for it, or null when none was. */
        void camera(String address, String password);

        String user();

        String password();

        String address();

        /** Nothing was found: typing the address is the other way. */
        void offerTyping();

        /** Something on the card has changed. */
        void changed(boolean attention);
    }

    private static final int PORT = 80;

    private final Activity screen;
    private final Look look;
    private final Chosen chosen;
    private final SharedPreferences saved;
    private final Button find;
    private final TextView said;
    private final Button wifi;
    private final LinearLayout list;
    /** The cameras saved with the person's account, by name. */
    private final LinearLayout mine;
    private String shownMine = "";
    /** The addresses of the cameras in the list. The screen puts this where addresses are typed, out of sight. */
    final TextView where;
    private boolean busy;

    FindCamera(Activity screen, Look look, LinearLayout card, Chosen chosen) {
        this.screen = screen;
        this.look = look;
        this.chosen = chosen;
        saved = screen.getSharedPreferences("camera", Activity.MODE_PRIVATE);
        find = look.add(card, look.button(screen.getString(R.string.find), Look.Kind.MAIN, v -> search(null)), 2);
        said = look.add(card, look.text("", 15, look.text), 6);
        wifi = look.add(card, look.button(screen.getString(R.string.router_wifi), Look.Kind.PLAIN, v -> screen.startActivity(
                new Intent(Build.VERSION.SDK_INT >= 29 ? Settings.Panel.ACTION_WIFI : Settings.ACTION_WIFI_SETTINGS))), 6);
        list = look.add(card, look.column(), 0);
        mine = look.add(card, look.column(), 0);
        where = look.text("", 13, look.quiet);
        said.setVisibility(View.GONE);
        wifi.setVisibility(View.GONE);
    }

    /** A person typed in the address field: what is there now is theirs, and no search changes it. */
    void typed() {
        saved.edit().putBoolean("found", false).apply();
    }

    /** Whether the field holds the address of a camera that was found here, not one that was typed. */
    private boolean found(String address) {
        return saved.getBoolean("found", false) && address.equals(saved.getString("address", ""));
    }

    /** The remembered name of the camera at this address, or empty. */
    String name(String address) {
        return address.equals(saved.getString("address", "")) ? saved.getString("name", "") : "";
    }

    /**
     * The camera was chosen here before and the field still has its address: if nothing answers there, looks for it. With the
     * password at hand it is known again by its serial number and the address is changed; otherwise it is there to tap.
     */
    void check() {
        String address = chosen.address();
        String host = Addresses.host(address);
        if (busy || host.isEmpty() || !found(address) || !PhoneRoute.onWifi(screen)) {
            return;
        }
        busy = true;
        new Thread(() -> {
            PhoneRoute route = new PhoneRoute(screen, false);
            boolean there;
            try (java.net.Socket socket = route.connect(host, PORT, 2_000)) {
                there = true;
            } catch (IOException e) {
                there = false;
            }
            route.close();
            boolean gone = !there;
            screen.runOnUiThread(() -> {
                busy = false;
                if (gone && address.equals(chosen.address()) && found(address) && !screen.isDestroyed()) {
                    search(host);
                }
            });
        }, "camera check").start();
    }

    /** `missing` is the address the remembered camera no longer answers at, or null for a search that was asked for. */
    private void search(String missing) {
        if (busy) {
            return;
        }
        list.removeAllViews();
        where.setText("");
        if (!PhoneRoute.onWifi(screen)) {
            say(screen.getString(R.string.find_no_wifi), true);
            return;
        }
        say(screen.getString(R.string.find_looking), false);
        busy = true;
        find.setEnabled(false);
        String user = chosen.user();
        String password = chosen.password();
        Finder.Make make = make();
        String serial = saved.getString("serial", "");
        new Thread(() -> {
            PhoneRoute route = new PhoneRoute(screen, false);
            List<Finder.Found> cameras = new ArrayList<>();
            Finder.Found again = null;
            String wrong = null;
            try {
                android.net.LinkAddress mine = route.address();
                List<Finder.Found> named = new ArrayList<>();
                Thread onvif = new Thread(() -> named.addAll(Finder.onvif(route::bind, 3_000)), "onvif");
                onvif.start();
                List<Finder.Found> swept = Finder.sweep(route,
                        Finder.hosts(mine.getAddress().getHostAddress(), mine.getPrefixLength()), PORT);
                onvif.join();
                cameras = Finder.merge(swept, named);
                if (missing != null && !password.isEmpty() && !serial.isEmpty()) {
                    for (Finder.Found one : cameras) {
                        if (one.make == make) {
                            try {
                                Finder.Found is = Finder.identify(route, one.host, PORT, one.make, user, password);
                                if (is.serial.equals(serial)) {
                                    again = is;
                                    break;
                                }
                            } catch (IOException e) {
                                // Another camera, with another password.
                            }
                        }
                    }
                }
            } catch (IOException | RuntimeException e) {
                wrong = Setup.plain(String.valueOf(e.getMessage()));
            } catch (InterruptedException e) {
                wrong = e.getClass().getSimpleName();
            }
            route.close();
            List<Finder.Found> all = cameras;
            Finder.Found same = again;
            String failed = wrong;
            screen.runOnUiThread(() -> {
                busy = false;
                find.setEnabled(true);
                if (screen.isDestroyed()) {
                    return;
                }
                if (failed != null) {
                    say(failed, true);
                } else if (same != null && found(chosen.address())) {
                    remember(same);
                    chosen.camera(same.address(), null);
                    say(screen.getString(R.string.find_moved), false);
                } else if (all.isEmpty()) {
                    say(screen.getString(missing == null ? R.string.find_none : R.string.find_gone), true);
                    if (missing == null) {
                        chosen.offerTyping();
                    }
                } else {
                    say(screen.getString(missing == null ? R.string.find_pick : R.string.find_elsewhere), false);
                    show(all);
                    if (missing != null) {
                        chosen.changed(true);
                    }
                }
            });
        }, "find camera").start();
    }

    private void show(List<Finder.Found> cameras) {
        List<String> names = new ArrayList<>();
        for (Finder.Found one : cameras) {
            String name = !one.name.isEmpty() ? one.name : name(one.address());
            if (name.isEmpty()) {
                name = screen.getString(one.make == Finder.Make.REOLINK ? R.string.find_reolink : R.string.find_dahua);
            }
            names.add(name);
        }
        List<String> titles = Setup.apart(names);
        StringBuilder addresses = new StringBuilder();
        for (int i = 0; i < cameras.size(); i++) {
            Finder.Found one = cameras.get(i);
            String title = titles.get(i);
            look.add(list, look.button(title, Look.Kind.OUTLINE, v -> askPassword(one, title)), 8);
            addresses.append(i == 0 ? "" : "\n").append(screen.getString(R.string.find_at, title, one.host));
        }
        where.setText(addresses);
    }

    /** Lists the account's cameras under "Find camera". */
    void saved(List<Ttt.Camera> cameras) {
        List<String> names = new ArrayList<>();
        StringBuilder all = new StringBuilder();
        for (Ttt.Camera one : cameras) {
            names.add(one.name);
            all.append(one.name).append('\t').append(one.serial).append('\t').append(one.address).append('\n');
        }
        String now = all.toString();
        if (now.equals(shownMine)) {
            return;
        }
        shownMine = now;
        mine.removeAllViews();
        if (names.isEmpty()) {
            return;
        }
        look.add(mine, look.text(screen.getString(R.string.saved_cameras), 13, look.quiet), 10);
        List<String> titles = Setup.apart(names);
        for (int i = 0; i < cameras.size(); i++) {
            Ttt.Camera one = cameras.get(i);
            String title = titles.get(i);
            look.add(mine, look.button(title, Look.Kind.OUTLINE,
                    v -> askPassword(title, password -> logInSaved(one, title, password))), 8);
        }
    }

    /** Where it was last, if it still answers there; else it is looked for and known by its serial number. */
    private void logInSaved(Ttt.Camera camera, String name, String password) {
        if (busy || password.isEmpty()) {
            return;
        }
        if (!PhoneRoute.onWifi(screen)) {
            say(screen.getString(R.string.find_no_wifi), true);
            return;
        }
        busy = true;
        find.setEnabled(false);
        say(screen.getString(R.string.find_connecting, name), false);
        String user = chosen.user();
        Finder.Make make = "dahua".equalsIgnoreCase(camera.type) ? Finder.Make.DAHUA : Finder.Make.REOLINK;
        new Thread(() -> {
            PhoneRoute route = new PhoneRoute(screen, false);
            Finder.Found is = null;
            String wrong = null;
            try {
                String host = camera.address == null ? "" : Addresses.host(camera.address);
                boolean there = false;
                if (Addresses.local(host)) {
                    try (java.net.Socket socket = route.connect(host, PORT, 2_000)) {
                        there = true;
                    } catch (IOException e) {
                        // Moved, or switched off.
                    }
                }
                if (there) {
                    is = Finder.identify(route, host, PORT, make, user, password);
                    if (!Finder.same(camera.serial, is.serial)) {
                        is = null;
                    }
                }
                if (is == null) {
                    android.net.LinkAddress own = route.address();
                    for (Finder.Found one : Finder.sweep(route,
                            Finder.hosts(own.getAddress().getHostAddress(), own.getPrefixLength()), PORT)) {
                        if (one.make != make || camera.serial == null || camera.serial.isEmpty()) {
                            continue;
                        }
                        try {
                            Finder.Found asked = Finder.identify(route, one.host, PORT, make, user, password);
                            if (asked.serial.equalsIgnoreCase(camera.serial)) {
                                is = asked;
                                break;
                            }
                        } catch (IOException e) {
                            // Another camera, with another password.
                        }
                    }
                }
            } catch (IOException | RuntimeException e) {
                wrong = Setup.plain(String.valueOf(e.getMessage()));
            } catch (InterruptedException e) {
                wrong = e.getClass().getSimpleName();
            }
            route.close();
            Finder.Found known = is;
            String failed = wrong;
            screen.runOnUiThread(() -> loggedIn(known, name, password, failed != null ? failed
                    : screen.getString(R.string.saved_not_found, name)));
        }, "saved camera").start();
    }

    private void askPassword(Finder.Found camera, String name) {
        askPassword(name, password -> logIn(camera, name, password));
    }

    private void askPassword(String name, java.util.function.Consumer<String> then) {
        EditText typed = look.input(InputType.TYPE_TEXT_VARIATION_PASSWORD);
        new AlertDialog.Builder(screen).setTitle(screen.getString(R.string.find_password, name)).setView(look.hidden(typed, R.string.secret_camera))
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(android.R.string.ok, (dialog, which) -> then.accept(typed.getText().toString()))
                .show();
    }

    private void logIn(Finder.Found camera, String name, String password) {
        if (busy || password.isEmpty()) {
            return;
        }
        busy = true;
        find.setEnabled(false);
        say(screen.getString(R.string.find_connecting, name), false);
        String user = chosen.user();
        new Thread(() -> {
            PhoneRoute route = new PhoneRoute(screen, false);
            Finder.Found is = null;
            String wrong = null;
            try {
                is = Finder.identify(route, camera.host, PORT, camera.make, user, password);
            } catch (IOException | RuntimeException e) {
                wrong = Setup.plain(String.valueOf(e.getMessage()));
            }
            route.close();
            Finder.Found known = is;
            String failed = wrong;
            screen.runOnUiThread(() -> loggedIn(known, name, password, failed));
        }, "camera login").start();
    }

    private void loggedIn(Finder.Found known, String name, String password, String failed) {
        busy = false;
        find.setEnabled(true);
        if (screen.isDestroyed()) {
            return;
        }
        if (known == null) {
            // The list stays: a tap asks for the password again.
            say(failed, false);
            return;
        }
        list.removeAllViews();
        where.setText("");
        remember(known);
        chosen.camera(known.address(), password);
        say(screen.getString(R.string.find_done, known.name.isEmpty() ? name : known.name), false);
    }

    private Finder.Make make() {
        return "DAHUA".equals(saved.getString("make", "")) ? Finder.Make.DAHUA : Finder.Make.REOLINK;
    }

    private void remember(Finder.Found camera) {
        saved.edit().putBoolean("found", true).putString("address", camera.address()).putString("make", camera.make.name()).putString("name", camera.name)
                .putString("serial", camera.serial).apply();
    }

    private void say(String what, boolean offerWifi) {
        said.setText(what);
        said.setVisibility(View.VISIBLE);
        wifi.setVisibility(offerWifi ? View.VISIBLE : View.GONE);
        chosen.changed(false);
    }
}
