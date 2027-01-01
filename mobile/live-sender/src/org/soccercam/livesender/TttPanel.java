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
 * The Team Tech Tools part at the top of the screen: signing in, and the game to stream. The bottom button takes the other
 * steps through here. A pasted stream key works without any of it.
 */
final class TttPanel {
    /** What the screen does when something here changed. */
    interface Screen {
        void changed();

        /** A pasted stream key is what the stream goes to. */
        boolean keyed();
    }

    /** Kept while the app runs, so that a screen made anew does not ask again. */
    private static Ttt.Options options;
    /** The service does not offer streams to this account: then nothing of it shows. */
    private static boolean notOffered;
    private static String wrong;
    private static boolean busy;
    /** A stream is being made, or its address asked for. */
    private static boolean making;
    /** The person picked the game: asking the service again does not change it. */
    private static boolean pickedByHand;
    /** Just signed in: Google's sheet comes up once by itself when the permission is still to be given. */
    private static boolean askGoogle;
    private static int picked = -1;
    /** Whether the game picker has been on the screen: only then is the game one the person saw. */
    private static boolean offering;

    private final Activity screen;
    private final Screen out;
    private final TextView said;
    private final Button signIn;
    private final Button game;
    private final TextView gameHead;
    private final Button end;

    TttPanel(Activity screen, Look look, LinearLayout list, Screen out) {
        this.screen = screen;
        this.out = out;
        signIn = look.add(list, look.button(screen.getString(R.string.ttt_sign_in), Look.Kind.OUTLINE, v -> signIn()), 4);
        gameHead = look.add(list, look.text(screen.getString(R.string.ttt_team_game), 13, look.quiet), 4);
        // Drawn as a drop-down, not as one more button: a box like the fields, its value at the left.
        game = look.add(list, look.button("", Look.Kind.PLAIN, v -> pickGame()), 4);
        game.setBackground(look.box(look.card, look.line, 12));
        game.setGravity(android.view.Gravity.START | android.view.Gravity.CENTER_VERTICAL);
        game.setTextColor(look.text);
        game.setTextSize(20);
        game.setMinHeight(look.dp(68));
        said = look.add(list, look.text("", 15, look.text), 4);
        end = look.add(list, look.button(screen.getString(R.string.ttt_end), Look.Kind.PLAIN, v -> askEnd()), 4);
    }

    /** Asks the service again what there is: on coming to the front, and after signing in. */
    void refresh() {
        TttPhone.sendPending(screen);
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
                    picked = byTime(fetched);
                    for (int i = 0; pickedByHand && i < fetched.games.size(); i++) {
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

    /** A stream went live: a game picked by hand has had its turn, and the time of day picks again. */
    static void wentLive() {
        pickedByHand = false;
    }

    /** The game to offer now. */
    private static int byTime(Ttt.Options from) {
        java.time.LocalTime time = java.time.LocalTime.now();
        return from.likely(LocalDate.now().toString(), time.getHour() * 60 + time.getMinute());
    }

    /** The game the person saw in the picker, or null: for a stream made with a pasted key. */
    static Ttt.Game shownGame() {
        return offering ? pickedGame() : null;
    }

    private static Ttt.Game pickedGame() {
        Ttt.Options now = options;
        return now != null && picked >= 0 && picked < now.games.size() ? now.games.get(picked) : null;
    }

    /** The saved cameras of the account, for the Camera card. */
    Ttt.Options options() {
        return TttPhone.signedIn(screen) && !notOffered ? options : null;
    }

    /** What the YouTube side still asks for before Go live, or null. Signed out is not asked about here. */
    Setup.Need need() {
        TttPhone.Chosen chosen = TttPhone.chosen(screen);
        if (chosen != null && !chosen.id.isEmpty()) {
            // Its address has to be asked for again after a restart.
            return TttPhone.ingest(chosen) == null && !GoogleAccess.allowed(screen) ? Setup.Need.GOOGLE : null;
        }
        if (notOffered) {
            return Setup.Need.STREAM;
        }
        if (options == null) {
            return wrong != null && !busy ? Setup.Need.AGAIN : Setup.Need.ASKING;
        }
        if (!YouTube.allowance(options.project)) {
            return options.setupUrl != null ? Setup.Need.SET_UP : Setup.Need.STREAM;
        }
        return !GoogleAccess.allowed(screen) ? Setup.Need.GOOGLE : pickedGame() == null ? Setup.Need.STREAM : null;
    }

    boolean making() {
        return making;
    }

    void again() {
        wrong = null;
        refresh();
    }

    void allowGoogle() {
        wrong = null;
        GoogleAccess.ask(screen, out::changed);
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
        boolean keyed = out.keyed() && !made;
        boolean offered = in && !notOffered && options != null;
        boolean allowance = offered && YouTube.allowance(options.project);
        boolean allowed = GoogleAccess.allowed(screen);
        String text;
        if (SignInService.waiting()) {
            text = screen.getString(R.string.ttt_waiting);
        } else if (made) {
            text = screen.getString(TttPhone.ingest(chosen) != null ? R.string.ttt_filled : R.string.ttt_again, chosen.title);
        } else if (keyed) {
            text = screen.getString(R.string.key_used);
        } else if (!in) {
            text = SignInService.failed() != null ? SignInService.failed() : "";
        } else if (wrong != null) {
            text = wrong;
        } else if (busy && options == null) {
            text = screen.getString(R.string.ttt_asking);
        } else if (allowance && !allowed) {
            text = GoogleAccess.failed() != null ? GoogleAccess.failed() : screen.getString(R.string.youtube_why);
        } else if (offered && !allowance) {
            text = screen.getString(R.string.ttt_no_allowance);
        } else {
            text = "";
        }
        if (!text.contentEquals(said.getText())) {
            said.setText(text);
        }
        show(said, !text.isEmpty());
        show(signIn, !in && !keyed);
        boolean picking = offered && !made && !keyed;
        // Again with every look at the screen: the app may have been left open since the last game.
        if (offered && !pickedByHand) {
            picked = byTime(options);
        }
        offering = picking;
        show(gameHead, picking);
        show(game, picking);
        if (picking && pickedGame() != null) {
            String title = screen.getString(R.string.ttt_for, label(pickedGame()));
            if (!title.contentEquals(game.getText())) {
                game.setText(title);
            }
        }
        game.setEnabled(!making);
        show(end, made && SendService.job == null);
        if (askGoogle && allowance && screen.hasWindowFocus()) {
            askGoogle = false;
            if (!allowed) {
                allowGoogle();
            }
        }
    }

    private String label(Ttt.Game one) {
        return TttPhone.streamed(screen, one.gameId) ? screen.getString(R.string.ttt_streamed, one.title()) : one.title();
    }

    private static void show(View view, boolean shown) {
        view.setVisibility(shown ? View.VISIBLE : View.GONE);
    }

    void signIn() {
        wrong = null;
        notOffered = false;
        options = null;
        askGoogle = true;
        SignInService.start(screen);
        out.changed();
    }

    void askSignOut() {
        new AlertDialog.Builder(screen).setTitle(R.string.ttt_sign_out_ask).setMessage(R.string.ttt_sign_out_what)
                .setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.ttt_sign_out_yes, (dialog, which) -> {
                    // The stream in hand is ended at YouTube first: signed out, nothing would remember it.
                    TttPhone.end(screen);
                    offering = false;
                    askGoogle = false;
                    TttPhone.forget(screen);
                    options = null;
                    notOffered = false;
                    wrong = null;
                    out.changed();
                }).show();
    }

    void signOutGoogle() {
        GoogleAccess.forget(screen);
        wrong = null;
        out.changed();
    }

    void openSetUp() {
        if (options != null && options.setupUrl != null && options.setupUrl.startsWith("https://")) {
            try {
                screen.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(options.setupUrl)));
            } catch (android.content.ActivityNotFoundException e) {
                wrong = options.setupUrl;
                out.changed();
            }
        } else {
            wrong = screen.getString(R.string.ttt_no_allowance);
            out.changed();
        }
    }

    void pickGame() {
        if (options == null) {
            return;
        }
        String[] titles = new String[options.games.size()];
        for (int i = 0; i < titles.length; i++) {
            titles[i] = label(options.games.get(i));
        }
        new AlertDialog.Builder(screen).setTitle(R.string.ttt_pick).setSingleChoiceItems(titles, picked, (dialog, which) -> {
            picked = which;
            pickedByHand = true;
            dialog.dismiss();
            render();
        }).setNegativeButton(R.string.seam_not_now, null).show();
    }

    /** Makes the stream for the game on the screen, then goes on. */
    void create(Runnable then) {
        Ttt.Game chosen = pickedGame();
        if (chosen != null && options != null) {
            String project = options.project;
            work(() -> TttPhone.make(screen.getApplicationContext(), project, chosen), then);
        }
    }

    /** Gets the address of the stream in hand again, as after a restart, then goes on. */
    void fetchAddress(Runnable then) {
        work(() -> TttPhone.fetch(screen.getApplicationContext()), then);
    }

    private interface Work {
        void run() throws IOException;
    }

    private void work(Work what, Runnable then) {
        if (making) {
            return;
        }
        making = true;
        wrong = null;
        out.changed();
        TttPhone.WORK.execute(() -> {
            Exception failed = null;
            try {
                what.run();
            } catch (IOException | RuntimeException e) {
                failed = e;
            }
            Exception problem = failed;
            screen.runOnUiThread(() -> {
                making = false;
                if (screen.isDestroyed()) {
                    return;
                }
                out.changed();
                if (problem == null) {
                    then.run();
                    return;
                }
                wrong = TttPhone.why(problem);
                // The reason goes in front of the person.
                new AlertDialog.Builder(screen).setMessage(wrong).setPositiveButton(android.R.string.ok, null).show();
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
