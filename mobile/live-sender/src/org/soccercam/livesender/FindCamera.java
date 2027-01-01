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
 * learns its name. The name, make, serial and address are kept to know the camera again; the password is not kept on the phone.
 * Signed in to Team Tech Tools, the password of one of the account's cameras is saved there once the camera has taken it,
 * wherever it was typed, and filled in from there.
 */
final class FindCamera {
    /** What the screen does with a camera that was chosen. */
    interface Chosen {
        /** Its address, and the password that was typed for it, or null when none was. */
        void camera(String address, String password);

        String user();

        String password();

        String address();

        /** The camera has just taken the password that is there now. */
        void accepted();

        /** Whether it has taken the password that is there now. */
        boolean taken();

        /** The camera in hand is not where it was: the ways to another one must be in sight. */
        void reveal();

        /** A saved camera was tapped: the Camera card must be in sight. */
        void showCamera();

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
    final LinearLayout mine;
    private String shownMine = "";
    private List<Ttt.Camera> account = new ArrayList<>();
    /** Cameras whose saved password did not work, and those already asked for one by itself. */
    private final java.util.Set<String> refused = new java.util.HashSet<>();
    private final java.util.Set<String> asked = new java.util.HashSet<>();
    /** What was sent to be saved, and the cameras whose saved password was removed here: neither is sent again by itself. */
    private final java.util.Set<String> sent = new java.util.HashSet<>();
    private final java.util.Set<String> removed = new java.util.HashSet<>();
    /** The addresses of the cameras in the list. The screen puts this where addresses are typed, out of sight. */
    final TextView where;
    private boolean busy;
    /** Whether "Find camera" is drawn as the main thing to tap, as it starts. */
    private boolean mainFind = true;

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
        if (missing != null) {
            chosen.reveal();
        }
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
                    // It was known by logging in with the password that is there.
                    chosen.accepted();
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

    /** The ways to a camera: out of sight while one is in hand, and then not the main thing on the card. */
    void offer(boolean shown, boolean main) {
        int visibility = shown ? View.VISIBLE : View.GONE;
        if (main != mainFind) {
            mainFind = main;
            look.kind(find, main ? Look.Kind.MAIN : Look.Kind.OUTLINE);
        }
        find.setVisibility(visibility);
        list.setVisibility(visibility);
    }

    /** Looks for cameras, as "Find camera" does. */
    void find() {
        search(null);
    }

    /**
     * Saves the password that the camera has just taken, or took earlier, with the account's camera that it is.
     * `now` says that it has just been taken: then it is sent even when sent or removed before.
     */
    void taken(boolean now) {
        String address = chosen.address();
        String password = chosen.password();
        if (account.isEmpty() || password.isEmpty() || !Addresses.needsPassword(address)) {
            return;
        }
        boolean known = address.equals(saved.getString("address", ""));
        Ttt.Camera one = Setup.mine(account, address.equals(saved.getString("accountAt", "")) ? saved.getString("account", "") : "",
                known ? saved.getString("serial", "") : "", name(address), Addresses.host(address));
        if (one == null) {
            return;
        }
        if (now) {
            removed.remove(one.id);
            sent.remove(one.id + "\n" + password);
        }
        if (!removed.contains(one.id) && !sent.contains(one.id + "\n" + password)) {
            keepPassword(one, password);
        }
    }

    /** The camera did not take the password that came from the account: the next try asks for it. */
    void refused() {
        Ttt.Camera one = mineBySerial(saved.getString("serial", ""));
        if (one != null && chosen.password().equals(TttPhone.knownPassword(one.id))) {
            refused.add(one.id);
            TttPhone.forgetPassword(one.id);
        }
    }

    /** Lists the account's cameras under "Find camera". */
    void saved(List<Ttt.Camera> cameras) {
        account = cameras;
        fillIn();
        if (chosen.taken()) {
            taken(false);
        }
        List<String> names = new ArrayList<>();
        StringBuilder all = new StringBuilder();
        for (Ttt.Camera one : cameras) {
            names.add(one.name);
            all.append(one.name).append('\t').append(one.hasPassword).append('\t').append(one.serial).append('\t').append(one.address).append('\n');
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
            LinearLayout row = look.add(mine, look.row(), 8);
            row.addView(look.button(title, Look.Kind.OUTLINE, v -> pickSaved(one, title)),
                    new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1));
            if (one.hasPassword) {
                Button more = look.button("\u22EE", Look.Kind.PLAIN, v -> askRemove(one, title));
                more.setContentDescription(screen.getString(R.string.password_remove));
                row.addView(more, new LinearLayout.LayoutParams(look.dp(56), LinearLayout.LayoutParams.WRAP_CONTENT));
            }
        }
    }

    /** One of the account's cameras was tapped: with its password saved, it is filled in; else it is asked for. */
    private void pickSaved(Ttt.Camera camera, String name) {
        if (busy) {
            return;
        }
        chosen.showCamera();
        String note = camera.id == null ? null : screen.getString(R.string.password_will_save);
        java.util.function.Consumer<String> typed = password -> logInSaved(camera, name, password, false);
        if (!camera.hasPassword || refused.contains(camera.id)) {
            askPassword(name, note, typed);
            return;
        }
        say(screen.getString(R.string.find_connecting, name), false);
        fetch(camera, password -> {
            if (password == null) {
                askPassword(name, note, typed);
            } else {
                logInSaved(camera, name, password, true);
            }
        });
    }

    /** Gets the saved password off the screen's thread; null when there is none or it can't be had now. */
    private void fetch(Ttt.Camera camera, java.util.function.Consumer<String> then) {
        TttPhone.WORK.execute(() -> {
            String got = null;
            try {
                got = TttPhone.cameraPassword(screen.getApplicationContext(), camera.id);
            } catch (IOException | RuntimeException e) {
                // Asked for instead.
            }
            String password = got;
            screen.runOnUiThread(() -> {
                if (!screen.isDestroyed()) {
                    then.accept(password);
                }
            });
        });
    }

    /** The camera in the field is one of the account's with a saved password, and none is typed: it is filled in. */
    private void fillIn() {
        String address = chosen.address();
        String serial = saved.getString("serial", "");
        if (serial.isEmpty() || !found(address) || !chosen.password().isEmpty()) {
            return;
        }
        Ttt.Camera one = mineBySerial(serial);
        if (one == null || !one.hasPassword || !asked.add(one.id)) {
            return;
        }
        fetch(one, password -> {
            if (password != null && chosen.password().isEmpty() && address.equals(chosen.address())) {
                chosen.camera(address, password);
            }
        });
    }

    private Ttt.Camera mineBySerial(String serial) {
        for (Ttt.Camera one : account) {
            if (one.id != null && one.serial != null && !one.serial.isEmpty() && one.serial.equalsIgnoreCase(serial)) {
                return one;
            }
        }
        return null;
    }

    /** Saves a password the camera has just taken with the account, and says so. */
    private void keepPassword(Ttt.Camera camera, String password) {
        if (camera.id == null || password.length() > 128 || !TttPhone.signedIn(screen)) {
            return;
        }
        refused.remove(camera.id);
        if (camera.hasPassword && password.equals(TttPhone.knownPassword(camera.id))) {
            return;
        }
        sent.add(camera.id + "\n" + password);
        TttPhone.WORK.execute(() -> {
            boolean kept = false;
            try {
                TttPhone.saveCameraPassword(screen.getApplicationContext(), camera.id, password);
                kept = true;
            } catch (IOException | RuntimeException e) {
                // Said below; the camera is connected either way.
            }
            boolean done = kept;
            screen.runOnUiThread(() -> {
                if (screen.isDestroyed()) {
                    return;
                }
                camera.hasPassword |= done;
                say(screen.getString(done ? R.string.password_kept : R.string.password_not_kept), false);
            });
        });
    }

    private void askRemove(Ttt.Camera camera, String name) {
        new AlertDialog.Builder(screen).setMessage(screen.getString(R.string.password_remove_ask, name))
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.password_remove_yes, (dialog, which) -> TttPhone.WORK.execute(() -> {
                    String wrong = null;
                    try {
                        TttPhone.removeCameraPassword(screen.getApplicationContext(), camera.id);
                    } catch (IOException | RuntimeException e) {
                        wrong = TttPhone.why(e);
                    }
                    String failed = wrong;
                    screen.runOnUiThread(() -> {
                        if (screen.isDestroyed()) {
                            return;
                        }
                        camera.hasPassword = failed != null;
                        asked.add(camera.id);
                        if (failed == null) {
                            removed.add(camera.id);
                        }
                        say(failed != null ? failed : screen.getString(R.string.password_removed), false);
                    });
                })).show();
    }

    /** Where it was last, if it still answers there; else it is looked for and known by its serial number. */
    private void logInSaved(Ttt.Camera camera, String name, String password, boolean fromAccount) {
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
            screen.runOnUiThread(() -> {
                if (known != null && camera.id != null) {
                    saved.edit().putString("account", camera.id).putString("accountAt", known.address()).apply();
                }
                loggedIn(known, name, password, failed != null ? failed : screen.getString(R.string.saved_not_found, name));
                if (known == null && fromAccount && camera.id != null) {
                    // The password may have changed on the camera: the next tap asks.
                    refused.add(camera.id);
                    TttPhone.forgetPassword(camera.id);
                }
            });
        }, "saved camera").start();
    }

    private void askPassword(Finder.Found camera, String name) {
        askPassword(name, account.isEmpty() ? null : screen.getString(R.string.password_may_save),
                password -> logIn(camera, name, password));
    }

    /** `note` says where the password goes besides the camera, or is null when it goes nowhere else. */
    private void askPassword(String name, String note, java.util.function.Consumer<String> then) {
        EditText typed = look.input(InputType.TYPE_TEXT_VARIATION_PASSWORD);
        look.askSecret(new AlertDialog.Builder(screen).setTitle(screen.getString(R.string.find_password, name)).setMessage(note)
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(android.R.string.ok, (dialog, which) -> then.accept(typed.getText().toString())),
                typed, R.string.secret_camera);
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
        chosen.accepted();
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
