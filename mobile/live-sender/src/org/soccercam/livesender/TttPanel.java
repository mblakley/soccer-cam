package org.soccercam.livesender;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.Uri;
import android.view.View;
import android.widget.Button;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.time.LocalDate;

/**
 * The Team Tech Tools part of the YouTube card: sign in, let the app use your YouTube channel, pick a game, one button for a
 * new stream. A pasted stream key works without any of it.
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
    /** Whether the game picker has been on the screen: only then is the game one the person saw. */
    private static boolean offering;

    private final Activity screen;
    private final Screen out;
    private final TextView said;
    private final View google;
    private final Button googleOut;
    private final Button signIn;
    private final Button setUp;
    private final Button game;
    private final TextView gameHead;
    private final Button make;
    private final Button end;
    private final Button signOut;

    TttPanel(Activity screen, Look look, LinearLayout card, Screen out) {
        this.screen = screen;
        this.out = out;
        said = look.add(card, look.text("", 15, look.text), 2);
        signIn = look.add(card, look.button(screen.getString(R.string.ttt_sign_in), Look.Kind.OUTLINE, v -> signIn()), 6);
        setUp = look.add(card, look.button(screen.getString(R.string.ttt_set_up), Look.Kind.MAIN, v -> openSetUp()), 6);
        google = googleButton(look, card);
        gameHead = look.add(card, look.text(screen.getString(R.string.ttt_team_game), 13, look.quiet), 8);
        // Drawn as a drop-down, not as one more button: a box like the fields, its value at the left.
        game = look.add(card, look.button("", Look.Kind.PLAIN, v -> pickGame()), 4);
        game.setBackground(look.box(look.background, look.line, 10));
        game.setGravity(android.view.Gravity.START | android.view.Gravity.CENTER_VERTICAL);
        game.setTextColor(look.text);
        make = look.add(card, look.button(screen.getString(R.string.ttt_new), Look.Kind.MAIN, v -> newStream()), 8);
        end = look.add(card, look.button(screen.getString(R.string.ttt_end), Look.Kind.PLAIN, v -> askEnd()), 8);
        googleOut = look.add(card, look.button(screen.getString(R.string.youtube_sign_out), Look.Kind.PLAIN, v -> {
            GoogleAccess.forget(screen);
            wrong = null;
            out.changed();
        }), 8);
        signOut = look.add(card, look.button(screen.getString(R.string.ttt_sign_out), Look.Kind.PLAIN, v -> signOut()), 8);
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
        boolean allowance = offered && YouTube.allowance(options.project);
        boolean allowed = GoogleAccess.allowed(screen);
        boolean ready = allowance && allowed;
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
            text = "";
        } else if (allowance) {
            text = GoogleAccess.failed() != null ? GoogleAccess.failed() : screen.getString(R.string.youtube_why);
        } else if (offered) {
            text = screen.getString(R.string.ttt_no_allowance);
        } else {
            text = "";
        }
        if (!text.contentEquals(said.getText())) {
            said.setText(text);
        }
        show(said, !text.isEmpty());
        show(signIn, !in);
        show(setUp, !made && offered && !allowance && options.setupUrl != null);
        show(google, !made && allowance && !allowed);
        show(googleOut, in && allowed);
        offering |= !made && ready;
        show(gameHead, !made && ready);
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

    /** Google's own "Sign in with Google" button, from its branding download, light or dark with the app. */
    private View googleButton(Look look, LinearLayout list) {
        ImageButton b = new ImageButton(screen);
        b.setImageResource(look.sun ? R.drawable.google_light : R.drawable.google_dark);
        b.setContentDescription(screen.getString(R.string.youtube_sign_in));
        b.setBackground(null);
        b.setAdjustViewBounds(true);
        b.setScaleType(ImageView.ScaleType.FIT_CENTER);
        // A 40 dp button in a 48 dp high touch area.
        float dp = screen.getResources().getDisplayMetrics().density;
        b.setPadding(0, (int) (4 * dp), 0, (int) (4 * dp));
        b.setMaxHeight((int) (48 * dp));
        b.setOnClickListener(v -> {
            wrong = null;
            GoogleAccess.ask(screen, out::changed);
        });
        return look.add(list, b, 6);
    }

    private void signIn() {
        wrong = null;
        notOffered = false;
        options = null;
        SignInService.start(screen);
        out.changed();
    }

    private void signOut() {
        offering = false;
        TttPhone.forget(screen);
        options = null;
        notOffered = false;
        wrong = null;
        out.changed();
    }

    private void openSetUp() {
        if (options != null && options.setupUrl != null && options.setupUrl.startsWith("https://")) {
            try {
                screen.startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(options.setupUrl)));
            } catch (android.content.ActivityNotFoundException e) {
                said.setText(options.setupUrl);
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
        Ttt.Game chosen = pickedGame();
        if (chosen != null) {
            String project = options.project;
            work(() -> TttPhone.make(screen.getApplicationContext(), project, chosen), null);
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
        if (busy) {
            return;
        }
        busy = true;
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
            done(() -> {
                if (problem == null) {
                    if (then != null && !screen.isDestroyed()) {
                        then.run();
                    }
                    return;
                }
                wrong = TttPhone.why(problem);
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
