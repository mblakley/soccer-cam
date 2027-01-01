package org.soccercam.livesender;

import android.accounts.Account;
import android.accounts.AccountManager;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.function.Consumer;

/**
 * "Sign in with Google", then a new unlisted YouTube stream with one tap. The sign-in is the phone's own: Android's account
 * manager asks Google for a short-lived token for the account picked here, so the app holds no client id, secret or stored
 * token. Google knows the app by its package name and signing key.
 */
final class YouTubeSection {
    /** The request code of the account picker and of Google's consent screen. */
    static final int PICK = 2;

    private static final String GOOGLE = "com.google";

    private final Activity screen;
    private final Consumer<String> destination;
    private final SharedPreferences saved;
    private final Button sign;
    private final Button make;
    private final Button share;
    private final Button end;
    private final Button out;
    private final TextView said;
    private boolean busy;

    /** `destination` takes the address of a new stream. */
    YouTubeSection(Activity screen, LinearLayout list, Consumer<String> destination) {
        this.screen = screen;
        this.destination = destination;
        saved = screen.getSharedPreferences("youtube", Activity.MODE_PRIVATE);
        sign = button(list, R.string.youtube_sign_in, v -> pick());
        make = button(list, R.string.youtube_new, v -> askNew());
        said = new TextView(screen);
        said.setTextIsSelectable(true);
        list.addView(said);
        share = button(list, R.string.youtube_share, v -> share());
        end = button(list, R.string.youtube_end, v -> askEnd());
        out = button(list, R.string.youtube_sign_out, v -> {
            saved.edit().remove("account").apply();
            said.setText("");
            show();
        });
        if (!video().isEmpty()) {
            said.setText(YouTube.watch(video()));
        }
        show();
    }

    /** What the account picker, or the consent screen, came back with. */
    void picked(int result, Intent data) {
        String name = data == null ? null : data.getStringExtra(AccountManager.KEY_ACCOUNT_NAME);
        if (result != Activity.RESULT_OK || (name == null && account().isEmpty())) {
            return;
        }
        if (name != null) {
            saved.edit().putString("account", name).apply();
        }
        show();
        // Asks for the permission now, at home, and not at the field.
        work(R.string.youtube_signing_in, () -> {
            tokens().get(null);
            return () -> said.setText(R.string.youtube_signed_in);
        });
    }

    private String account() {
        return saved.getString("account", "");
    }

    private String video() {
        return saved.getString("video", "");
    }

    private void pick() {
        screen.startActivityForResult(
                AccountManager.newChooseAccountIntent(null, null, new String[] {GOOGLE}, null, null, null, null), PICK);
    }

    /** Called off the screen's thread. Google's own screen comes up when it needs a yes from the person. */
    private YouTube.Tokens tokens() {
        AccountManager accounts = AccountManager.get(screen);
        Account account = new Account(account(), GOOGLE);
        return refused -> {
            if (refused != null) {
                accounts.invalidateAuthToken(GOOGLE, refused);
            }
            try {
                Bundle got = accounts.getAuthToken(account, "oauth2:" + YouTube.SCOPE, null, false, null, null).getResult();
                Intent ask = got.getParcelable(AccountManager.KEY_INTENT);
                if (ask != null) {
                    screen.runOnUiThread(() -> screen.startActivityForResult(ask, PICK));
                    throw new IOException(screen.getString(R.string.youtube_allow));
                }
                String token = got.getString(AccountManager.KEY_AUTHTOKEN);
                if (token == null) {
                    throw new IOException(screen.getString(R.string.youtube_no_token, ""));
                }
                return token;
            } catch (android.accounts.OperationCanceledException | android.accounts.AuthenticatorException e) {
                // For an app that Google has not been told about, the word is "UNREGISTERED_ON_API_CONSOLE".
                throw new IOException(screen.getString(R.string.youtube_no_token, String.valueOf(e.getMessage())));
            }
        };
    }

    private void askNew() {
        if (SendService.job != null) {
            said.setText(R.string.youtube_stop_first);
            return;
        }
        if (video().isEmpty()) {
            create();
            return;
        }
        new AlertDialog.Builder(screen).setMessage(R.string.youtube_replace).setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.youtube_new, (d, w) -> create()).show();
    }

    private void create() {
        String title = screen.getString(R.string.youtube_title,
                java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")));
        work(R.string.youtube_making, () -> {
            YouTube.Broadcast made = new YouTube(tokens()).create(title);
            saved.edit().putString("video", made.video).apply();
            return () -> {
                destination.accept(made.destination);
                said.setText(screen.getString(R.string.youtube_ready, YouTube.watch(made.video)));
            };
        });
    }

    private void share() {
        screen.startActivity(Intent.createChooser(
                new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, YouTube.watch(video())), null));
    }

    private void askEnd() {
        new AlertDialog.Builder(screen).setMessage(R.string.youtube_end_ask).setNegativeButton(R.string.seam_not_now, null)
                .setPositiveButton(R.string.youtube_end, (d, w) -> {
                    String video = video();
                    if (SendService.job != null) {
                        SendService.end(screen);
                    }
                    work(R.string.youtube_ending, () -> {
                        new YouTube(tokens()).end(video);
                        saved.edit().remove("video").apply();
                        return () -> said.setText(R.string.youtube_ended);
                    });
                }).show();
    }

    private interface Work {
        Runnable run() throws IOException;
    }

    private void work(int doing, Work what) {
        if (busy) {
            return;
        }
        busy = true;
        said.setText(doing);
        show();
        new Thread(() -> {
            Runnable then;
            try {
                then = what.run();
            } catch (IOException | RuntimeException e) {
                String why = e instanceof IOException ? e.getMessage() : e.getClass().getSimpleName();
                then = () -> said.setText(why);
            }
            Runnable done = then;
            screen.runOnUiThread(() -> {
                busy = false;
                done.run();
                show();
            });
        }, "youtube").start();
    }

    private void show() {
        boolean in = !account().isEmpty();
        show(sign, !in);
        show(make, in);
        show(out, in);
        show(share, !video().isEmpty());
        show(end, in && !video().isEmpty());
        for (Button b : new Button[] {sign, make, end, out}) {
            b.setEnabled(!busy);
        }
    }

    private static void show(View view, boolean shown) {
        view.setVisibility(shown ? View.VISIBLE : View.GONE);
    }

    private Button button(LinearLayout list, int text, View.OnClickListener tap) {
        Button b = new Button(screen);
        b.setText(text);
        b.setAllCaps(false);
        b.setOnClickListener(tap);
        list.addView(b);
        return b;
    }
}
