package org.soccercam.livesender;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.IntentSender;
import android.content.SharedPreferences;
import com.google.android.gms.auth.api.identity.AuthorizationClient;
import com.google.android.gms.auth.api.identity.AuthorizationRequest;
import com.google.android.gms.auth.api.identity.AuthorizationResult;
import com.google.android.gms.auth.api.identity.ClearTokenRequest;
import com.google.android.gms.auth.api.identity.Identity;
import com.google.android.gms.common.api.ApiException;
import com.google.android.gms.common.api.Scope;
import com.google.android.gms.tasks.Tasks;
import java.io.IOException;
import java.util.Collections;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * The person's permission for their YouTube channel, through Google's own sheet in Play services (`AuthorizationClient`). It
 * stays on this phone: the app holds no client id, secret or stored token, and Google knows it by its package name and signing
 * key. Nothing here is logged.
 */
final class GoogleAccess {
    /** The request code of Google's sheet. */
    static final int PICK = 2;
    private static final long WAIT_S = 30;

    /** Why the last try did not work, or null. */
    private static volatile String failed;

    private GoogleAccess() {}

    private static SharedPreferences prefs(Context context) {
        return context.getSharedPreferences("youtube", Context.MODE_PRIVATE);
    }

    static boolean allowed(Context context) {
        return prefs(context).getBoolean("allowed", false);
    }

    static String failed() {
        return failed;
    }

    /** The one permission; after signing out, Google is asked to let the account be chosen again. */
    private static AuthorizationRequest request(Context context) {
        AuthorizationRequest.Builder wanted = AuthorizationRequest.builder()
                .setRequestedScopes(Collections.singletonList(new Scope(YouTube.SCOPE)));
        if (prefs(context).getBoolean("choose", false)) {
            wanted.setPrompt(AuthorizationRequest.Prompt.SELECT_ACCOUNT);
        }
        return wanted.build();
    }

    /** From a screen in front: Google's sheet comes up if the person has to say yes. `then` runs when the answer is in. */
    static void ask(Activity screen, Runnable then) {
        failed = null;
        AuthorizationClient google = Identity.getAuthorizationClient(screen);
        google.authorize(request(screen)).addOnSuccessListener(screen, result -> {
            if (result.hasResolution()) {
                try {
                    screen.startIntentSenderForResult(result.getPendingIntent().getIntentSender(), PICK, null, 0, 0, 0);
                } catch (IntentSender.SendIntentException e) {
                    failed = why(screen, e);
                }
            } else {
                keep(screen, result);
            }
            then.run();
        }).addOnFailureListener(screen, e -> {
            failed = why(screen, e);
            then.run();
        });
    }

    /** What Google's sheet came back with; closed by the person, there may be nothing. */
    static void answered(Activity screen, Intent data) {
        if (data == null) {
            return;
        }
        try {
            keep(screen, Identity.getAuthorizationClient(screen).getAuthorizationResultFromIntent(data));
        } catch (ApiException e) {
            failed = why(screen, e);
        }
    }

    private static void keep(Context context, AuthorizationResult result) {
        if (result.getAccessToken() != null) {
            prefs(context).edit().putBoolean("allowed", true).remove("choose").apply();
        }
    }

    static void forget(Context context) {
        failed = null;
        prefs(context).edit().remove("allowed").putBoolean("choose", true).apply();
    }

    /** An app that Google has not been told about gets status 10 (developer error). */
    private static String why(Context context, Exception e) {
        return context.getString(R.string.youtube_no_token, String.valueOf(e.getMessage()));
    }

    /** A short-lived access token, asked for off the screen's thread. Never shows anything. */
    static YouTube.Tokens tokens(Context context) {
        Context app = context.getApplicationContext();
        return refused -> {
            AuthorizationClient google = Identity.getAuthorizationClient(app);
            try {
                if (refused != null) {
                    Tasks.await(google.clearToken(ClearTokenRequest.builder().setToken(refused).build()), WAIT_S,
                            TimeUnit.SECONDS);
                }
                AuthorizationResult result = Tasks.await(google.authorize(request(app)), WAIT_S, TimeUnit.SECONDS);
                if (result.hasResolution() || result.getAccessToken() == null) {
                    // Taken back at Google: the button comes up again.
                    prefs(app).edit().remove("allowed").apply();
                    throw new IOException(app.getString(R.string.youtube_allow));
                }
                return result.getAccessToken();
            } catch (ExecutionException | TimeoutException e) {
                throw new IOException(why(app, e), e);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException(why(app, e), e);
            }
        };
    }
}
