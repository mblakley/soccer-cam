package org.soccercam.livesender;

import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

/** One step of the setup: a mark that says whether it is done, its name, one line about it, and what opens under a tap. */
final class Card extends LinearLayout {
    enum Mark { DONE, TO_DO, WRONG, NONE }

    final LinearLayout body;
    private final Look look;
    private final TextView mark;
    private final TextView summary;
    private final TextView chevron;
    private final LinearLayout head;

    Card(Look look, int name) {
        super(look.context);
        this.look = look;
        setOrientation(VERTICAL);
        setBackground(look.box(look.card, look.line, 12));
        setPadding(look.dp(14), look.dp(4), look.dp(14), look.dp(4));
        head = look.row();
        head.setMinimumHeight(look.dp(62));
        head.setFocusable(true);
        head.setOnClickListener(v -> open(!isOpen()));
        mark = look.head("", 17, look.quiet);
        mark.setGravity(Gravity.CENTER);
        mark.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        head.addView(mark, new LayoutParams(look.dp(30), look.dp(30)));
        LinearLayout words = look.column();
        words.addView(look.head(look.context.getString(name), 20, look.text));
        summary = look.text("", 14, look.quiet);
        words.addView(summary);
        LayoutParams rest = new LayoutParams(0, LayoutParams.WRAP_CONTENT, 1);
        rest.leftMargin = look.dp(12);
        head.addView(words, rest);
        chevron = look.text("", 16, look.quiet);
        head.addView(chevron);
        addView(head);
        body = look.column();
        body.setPadding(0, 0, 0, look.dp(10));
        addView(body, new LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT));
        open(false);
        show(Mark.NONE, "");
    }

    boolean isOpen() {
        return body.getVisibility() == VISIBLE;
    }

    void open(boolean open) {
        body.setVisibility(open ? VISIBLE : GONE);
        chevron.setText(open ? "\u25B4" : "\u25BE");
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            head.setStateDescription(look.context.getString(open ? R.string.open : R.string.closed));
        }
    }

    private boolean needed;

    /** Opens when something on it starts to need doing, and with `close` folds away when that is done. A tap still works. */
    void need(boolean now, boolean close) {
        if (now != needed) {
            needed = now;
            if (now || close) {
                open(now);
            }
        }
    }

    void show(Mark state, String line) {
        int color = state == Mark.DONE ? look.ok : state == Mark.TO_DO ? look.warn : state == Mark.WRONG ? look.danger : look.quiet;
        mark.setText(state == Mark.DONE ? "\u2713" : state == Mark.NONE ? "\u2022\u2022\u2022" : "!");
        mark.setTextSize(state == Mark.NONE ? 12 : 17);
        mark.setTextColor(state == Mark.DONE ? look.card : color);
        android.graphics.drawable.GradientDrawable round = look.box(state == Mark.DONE ? color : 0, color, 99);
        mark.setBackground(round);
        if (!line.contentEquals(summary.getText())) {
            summary.setText(line);
        }
    }
}
