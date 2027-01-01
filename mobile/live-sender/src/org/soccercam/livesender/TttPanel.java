package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.time.LocalDate;

/**
 * The Team Tech Tools part of the YouTube card: sign in, pick a game, one button for a new stream. A pasted stream key works
 * without any of it.
 */
final class TttPanel {
    /** What the screen does when something here changed. */
    interface Screen {
        void changed();
    }

    /** Kept while the app runs, so that a screen made anew does not ask again. */
    private static Ttt.Options options;
    /** The service does not offer streams to this account: then nothing of it shows. */
    private static boolean notOffered;
    private static String wrong;
    private static boolean busy;
    private static int picked = -1;

    private final Activity screen;
    private final Screen out;
    private final TextView said;
    private final Button signIn;
    private final Button setUp;
    private final Button game;
    private final Button make;
    private final Button end;
    private final Button signOut;

    TttPanel(Activity screen, Look look, LinearLayout card, Screen out) {
        this.screen = screen;
        this.out = out;
        said = look.add(card, look.text("", 15, look.text), 2);
        signIn = look.add(card, look.button(screen.getString(R.string.ttt_sign_in), Look.Kind.OUTLINE, v -> signIn()), 6);
        setUp = look.add(card, look.button(screen.getString(R.string.ttt_set_up), Look.Kind.MAIN, v -> openSetUp()), 6);
        game = look.add(card, look.button("", Look.Kind.PLAIN, v -> pickGame()), 6);
        make = look.add(card, look.button(screen.getString(R.string.ttt_new), Look.Kind.MAIN, v -> newStream()), 8);
        end = look.add(card, look.button(screen.getString(R.string.ttt_end), Look.Kind.PLAIN, v -> askEnd()), 8);
        signOut = look.add(card, look.button(screen.getString(R.string.ttt_sign_out), Look.Kind.PLAIN, v -> signOut()), 8);
    }

    /** Asks the service again what there is: on coming to the front, and after signing in. */
    void refresh() {
        TttPhone.sendEnds(screen);
        if (busy || SignInService.waiting() || !TttPhone.signedIn(screen)) {
            render();
            return;
        }
        busy = true;
        render();
        TttPhone.WORK.execute(() -> {
            Ttt.Options got = null;
            Exception failed = null;
            try {
                got = TttPhone.call(screen, Ttt::setup);
            } catch (IOException | RuntimeException e) {
                failed = e;
            }
            Ttt.Options fetched = got;
            Exception problem = failed;
            done(() -> {
                notOffered = problem instanceof Ttt.Refused && ((Ttt.Refused) problem).status == 404;
                wrong = problem == null || notOffered || problem instanceof Ttt.SignedOut ? null : TttPhone.why(problem);
                if (fetched != null) {
                    String chosenGame = picked >= 0 && options != null && picked < options.games.size()
                            ? options.games.get(picked).title() : null;
                    options = fetched;
                    picked = fetched.likely(LocalDate.now().toString());
                    for (int i = 0; i < fetched.games.size(); i++) {
                        if (fetched.games.get(i).title().equals(chosenGame)) {
                            picked = i;
                        }
                    }
                } else if (problem instanceof Ttt.Refused || problem instanceof Ttt.SignedOut) {
                    options = null;
                }
            });
        });
    }

    private void done(Runnable what) {
        screen.runOnUiThread(() -> {
            busy = false;
            what.run();
            if (!screen.isDestroyed()) {
                out.changed();
            }
        });
    }

    /** The saved cameras of the account, for the Camera card. */
    Ttt.Options options() {
        return TttPhone.signedIn(screen) && !notOffered ? options : null;
    }

    void render() {
        boolean in = TttPhone.signedIn(screen);
        // A sign-in that ended after the app was back in front: nothing else would ask.
        if (in && options == null && !busy && !notOffered && wrong == null && !SignInService.waiting()) {
            refresh();
            return;
        }
        TttPhone.Chosen chosen = TttPhone.chosen(screen);
        boolean made = chosen != null && !chosen.id.isEmpty();
        boolean offered = in && !notOffered && options != null;
        boolean ready = offered && options.ready;
        String text;
        if (SignInService.waiting()) {
            text = screen.getString(R.string.ttt_waiting);
        } else if (made) {
            text = screen.getString(TttPhone.ingest(chosen) != null ? R.string.ttt_filled : R.string.ttt_again, chosen.title);
        } else if (!in) {
            text = SignInService.failed() != null ? SignInService.failed() : screen.getString(R.string.ttt_why);
        } else if (busy) {
            text = screen.getString(R.string.ttt_asking);
        } else if (wrong != null) {
            text = wrong;
        } else if (ready) {
            text = options.channel == null ? "" : screen.getString(R.string.ttt_channel, options.channel);
        } else if (offered) {
            text = problem(options.problem);
        } else {
            text = "";
        }
        if (!text.contentEquals(said.getText())) {
            said.setText(text);
        }
        show(said, !text.isEmpty());
        show(signIn, !in);
        show(setUp, !made && offered && !ready && options.connectUrl != null);
        show(game, !made && ready);
        show(make, !made && ready);
        if (ready && picked >= 0 && picked < options.games.size()) {
            String title = screen.getString(R.string.ttt_for, options.games.get(picked).title());
            if (!title.contentEquals(game.getText())) {
                game.setText(title);
            }
        }
        make.setEnabled(!busy);
        game.setEnabled(!busy);
        show(end, made && SendService.job == null);
        show(signOut, in);
    }

    private static void show(View view, boolean shown) {
        view.setVisibility(shown ? View.VISIBLE : View.GONE);
    }

    private String problem(String code) {
        int what = "youtube_reconnect".equals(code) ? R.string.ttt_reconnect
                : "youtube_allowance_missing".equals(code) ? R.string.ttt_no_allowance
                : "youtube_allowance_refused".equals(code) ? R.string.ttt_allowance_refused
                : "youtube_no_channel".equals(code) ? R.string.ttt_no_channel
                : "youtube_live_not_enabled".equals(code) ? R.string.ttt_live_off : R.string.ttt_not_connected;
        return screen.getString(what);
    }

    private void signIn() {
        wrong = null;
        notOffered = false;
        options = null;
        SignInService.start(screen);
        out.changed();
    }

    private void signOut() {
        TttPhone.forget(screen);
        options = null;
        notOffered = false;
        wrong = null;
        out.changed();
    }

    private void openSetUp() {
        if (options != null && options.connectUrl != null && options.connectUrl.startsWith("https://")) {
            try {
                screen.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(options.connectUrl)));
            } catch (android.content.ActivityNotFoundException e) {
                said.setText(options.connectUrl);
            }
        }
    }

    private void pickGame() {
        if (options == null) {
            return;
        }
        String[] titles = new String[options.games.size()];
        for (int i = 0; i < titles.length; i++) {
            titles[i] = options.games.get(i).title();
        }
        new AlertDialog.Builder(screen).setTitle(R.string.ttt_pick).setSingleChoiceItems(titles, picked, (dialog, which) -> {
            picked = which;
            dialog.dismiss();
            render();
        }).setNegativeButton(R.string.seam_not_now, null).show();
    }

    private void newStream() {
        if (options == null || picked < 0 || picked >= options.games.size()) {
            return;
        }
        Ttt.Game chosen = options.games.get(picked);
        make(chosen.teamId, chosen.gameId, null);
    }

    /** Gets the address of the stream in hand again, as after a restart, then goes on. */
    void fetchAddress(Runnable then) {
        TttPhone.Chosen chosen = TttPhone.chosen(screen);
        if (chosen != null) {
            make(chosen.teamId, chosen.gameId, then);
        }
    }

    private void make(String teamId, String gameId, Runnable then) {
        if (busy) {
            return;
        }
        busy = true;
        wrong = null;
        out.changed();
        TttPhone.WORK.execute(() -> {
            Exception failed = null;
            try {
                TttPhone.make(screen.getApplicationContext(), teamId, gameId);
            } catch (IOException | RuntimeException e) {
                failed = e;
            }
            Exception problem = failed;
            done(() -> {
                if (problem == null) {
                    if (then != null && !screen.isDestroyed()) {
                        then.run();
                    }
                    return;
                }
                wrong = TttPhone.why(problem);
                String code = problem instanceof Ttt.Refused ? ((Ttt.Refused) problem).code : "";
                if (code.startsWith("youtube_") && !code.equals("youtube_quota") && !code.equals("youtube_unavailable")
                        && options != null) {
                    options.ready = false;
                    options.problem = code;
                    wrong = null;
                }
                // With a stream in hand this card shows its name, so the reason goes in front of the person.
                if (then != null && !screen.isDestroyed()) {
                    new AlertDialog.Builder(screen).setMessage(TttPhone.why(problem))
                            .setPositiveButton(android.R.string.ok, null).show();
                }
            });
        });
    }

    private void askEnd() {
        new AlertDialog.Builder(screen).setTitle(R.string.ttt_end_ask).setMessage(R.string.ttt_end_what)
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.ttt_end, (dialog, which) -> {
                    TttPhone.end(screen);
                    out.changed();
                }).show();
    }
}
