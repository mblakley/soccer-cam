package org.soccercam.livesender;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.net.ConnectivityManager;
import android.net.LinkProperties;
import android.net.Network;
import android.net.http.SslError;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.WindowManager;
import android.webkit.SslErrorHandler;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.LinearLayout;
import android.widget.TextView;
import java.io.IOException;
import java.util.List;

/**
 * The web page on which a place wants people to sign in before its Wi-Fi gives internet. A phone's browser would ask for it over
 * mobile data and never see it, so this page goes over the travel router's Wi-Fi only. To the place the router is the one that
 * signs in: everything behind it has internet afterwards. It closes by itself once the internet answers.
 *
 * <p>Android can tie a web page to a network only for a whole process. So this screen has one of its own (see the manifest), and
 * the rest of the app keeps its connections as they are.
 */
public final class PortalActivity extends Activity {
    private static final String NAME = "name";
    private static final String GATEWAY = "gateway";
    private static final String PAGES = "pages";
    private static final long EVERY_MS = 3_000;
    /** After this long without anything to see, the next address is tried. */
    private static final long BLANK_MS = 12_000;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private PhoneRoute route;
    private Look style;
    private TextView status;
    private WebView page;
    private String gateway;
    private String[] pages;
    /** Which of `pages` is being tried. */
    private int at;
    /** A page has been shown: from then on a page that fails is the place's own matter. */
    private boolean opened;
    private boolean inFront;
    /** The network this process is tied to. */
    private volatile Network over;
    private volatile boolean closed;

    static Intent open(Activity from, String name, String gateway, List<String> pages) {
        return new Intent(from, PortalActivity.class).putExtra(NAME, name).putExtra(GATEWAY, gateway)
                .putExtra(PAGES, pages.toArray(new String[0]));
    }

    @Override
    @SuppressLint("SetJavaScriptEnabled")
    protected void onCreate(Bundle state) {
        Look.apply(this);
        super.onCreate(state);
        style = new Look(this);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        String name = getIntent().getStringExtra(NAME);
        gateway = getIntent().getStringExtra(GATEWAY);
        pages = getIntent().getStringArrayExtra(PAGES);
        route = new PhoneRoute(this, false);
        LinearLayout screen = style.column();
        screen.addView(style.title(getString(R.string.portal_title, name)));
        status = style.text(getString(R.string.portal_opening), 16, style.text);
        status.setPadding(style.dp(16), 0, style.dp(16), style.dp(10));
        screen.addView(status);
        if (Build.VERSION.SDK_INT >= 28) {
            // A web page in any other process of the app keeps its own things.
            try {
                WebView.setDataDirectorySuffix("signin");
            } catch (IllegalStateException e) {
                // Opened before in this process: set already.
            }
        }
        page = new WebView(this);
        WebSettings settings = page.getSettings();
        // Sign-in pages hardly ever work without these.
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setBuiltInZoomControls(true);
        settings.setDisplayZoomControls(false);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        page.setWebViewClient(new Pages());
        screen.addView(page, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1));
        LinearLayout row = style.row();
        row.setPadding(style.dp(16), style.dp(8), style.dp(16), style.dp(8));
        LinearLayout.LayoutParams half = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
        row.addView(style.button(getString(R.string.portal_again), Look.Kind.PLAIN, v -> begin()), half);
        LinearLayout.LayoutParams other = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1);
        other.leftMargin = style.dp(8);
        row.addView(style.button(getString(R.string.portal_close), Look.Kind.PLAIN, v -> finish()), other);
        screen.addView(row);
        Look.clearOfBars(screen);
        setContentView(screen);
        new Thread(this::watch, "sign-in page").start();
    }

    @Override
    protected void onResume() {
        super.onResume();
        inFront = true;
        page.onResume();
    }

    @Override
    protected void onPause() {
        super.onPause();
        // Such as to read a code in an e-mail. The page stays as it is.
        inFront = false;
        page.onPause();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        closed = true;
        handler.removeCallbacksAndMessages(null);
        ((android.view.ViewGroup) page.getParent()).removeView(page);
        page.destroy();
        route.close();
        getSystemService(ConnectivityManager.class).bindProcessToNetwork(null);
    }

    @Override
    @SuppressWarnings("deprecation")
    public void onBackPressed() {
        if (page.canGoBack()) {
            page.goBack();
        } else {
            super.onBackPressed();
        }
    }

    /** Ties this process to the router's Wi-Fi, opens the page on it, and asks every few seconds whether the internet answers. */
    private void watch() {
        Router check = new Router(route, route::gateway, "");
        ConnectivityManager networks = getSystemService(ConnectivityManager.class);
        while (!closed) {
            try {
                Network now = route.network();
                if (!gateway.equals(route.gateway())) {
                    throw new IOException(getString(R.string.portal_elsewhere));
                }
                if (!now.equals(over)) {
                    if (!networks.bindProcessToNetwork(now)) {
                        throw new IOException(getString(R.string.portal_vpn));
                    }
                    over = now;
                    handler.post(this::begin);
                }
                if (inFront && check.internet() == Router.End.ONLINE) {
                    // So that Android knows too, and doesn't leave this Wi-Fi for having no internet.
                    networks.reportNetworkConnectivity(now, true);
                    handler.post(() -> {
                        setResult(RESULT_OK);
                        finish();
                    });
                    return;
                }
            } catch (IOException e) {
                over = null;
                String why = Setup.plain(String.valueOf(e.getMessage()));
                handler.post(() -> status.setText(why));
            }
            try {
                Thread.sleep(EVERY_MS);
            } catch (InterruptedException e) {
                return;
            }
        }
    }

    /** From the first address on. */
    private void begin() {
        if (over == null || closed) {
            return;
        }
        at = 0;
        opened = false;
        status.setText(R.string.portal_opening);
        load();
    }

    private void load() {
        page.loadUrl(pages[at]);
        handler.removeCallbacks(blank);
        handler.postDelayed(blank, BLANK_MS);
    }

    private final Runnable blank = this::next;

    /** What was opened shows nothing: on to the next address, or it is said that none worked. */
    private void next() {
        handler.removeCallbacks(blank);
        if (!opened && at + 1 < pages.length) {
            at++;
            load();
        } else if (!opened) {
            status.setText(privateDns() ? R.string.portal_private_dns : R.string.portal_failed);
        }
    }

    /** The phone's own setting that names one fixed name service: no sign-in page can be found with it. */
    private boolean privateDns() {
        LinkProperties link = over == null || Build.VERSION.SDK_INT < 28 ? null
                : getSystemService(ConnectivityManager.class).getLinkProperties(over);
        return link != null && link.getPrivateDnsServerName() != null;
    }

    private final class Pages extends WebViewClient {
        private boolean failed;

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            // Pages that want to open another app would leave this network.
            String scheme = String.valueOf(request.getUrl().getScheme());
            return !scheme.equalsIgnoreCase("http") && !scheme.equalsIgnoreCase("https");
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
            if (!request.isForMainFrame() || closed) {
                return;
            }
            android.util.Log.i("SoccerCamLive", "sign-in page " + at + ": " + error.getErrorCode() + " " + error.getDescription());
            failed = true;
            // Not from inside this call.
            handler.removeCallbacks(blank);
            handler.post(blank);
        }

        @Override
        public void onPageStarted(WebView view, String url, android.graphics.Bitmap icon) {
            failed = false;
        }

        /** Something of a page can be seen. The browser's own page about an error counts for nothing. */
        @Override
        public void onPageCommitVisible(WebView view, String url) {
            if (!failed && !closed) {
                opened = true;
                handler.removeCallbacks(blank);
                status.setText(R.string.portal_how);
            }
        }

        @Override
        public void onReceivedSslError(WebView view, SslErrorHandler answer, SslError error) {
            // Common on these pages, whose address is only known inside the place. The person decides, every time.
            if (closed) {
                answer.cancel();
                return;
            }
            handler.removeCallbacks(blank);
            new AlertDialog.Builder(PortalActivity.this).setMessage(R.string.portal_unsafe)
                    .setNegativeButton(R.string.seam_not_now, (dialog, which) -> {
                        answer.cancel();
                        next();
                    })
                    .setPositiveButton(R.string.portal_go_on, (dialog, which) -> answer.proceed())
                    .setOnCancelListener(dialog -> {
                        answer.cancel();
                        next();
                    }).show();
        }
    }
}
