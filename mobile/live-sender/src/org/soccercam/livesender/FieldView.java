package org.soccercam.livesender;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.MotionEvent;
import android.view.View;
import java.util.ArrayList;
import java.util.List;

/** The camera's picture, on which a person taps the six points of the field and can drag them. */
final class FieldView extends View {
    /** Kept while the app runs, also when the phone is turned. */
    static volatile Bitmap picture;
    /** When it was taken, 0 for none. */
    static volatile long takenMs;
    /** The points were there before this picture, so they say nothing about it until the person has looked. */
    static volatile boolean old = true;
    static final List<double[]> POINTS = new ArrayList<>();

    private final Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Runnable changed;
    private int held = -1;

    FieldView(Context context, Runnable changed) {
        super(context);
        this.changed = changed;
        setContentDescription(context.getString(R.string.field_picture));
    }

    static double[][] points() {
        return POINTS.toArray(new double[0][]);
    }

    @Override
    protected void onMeasure(int width, int height) {
        int w = MeasureSpec.getSize(width);
        Bitmap shown = picture;
        setMeasuredDimension(w, shown == null ? 0 : w * shown.getHeight() / shown.getWidth());
    }

    @Override
    protected void onDraw(Canvas canvas) {
        Bitmap shown = picture;
        if (shown == null) {
            return;
        }
        int w = getWidth();
        int h = getHeight();
        canvas.drawBitmap(shown, null, new RectF(0, 0, w, h), paint);
        float dot = 5 * getResources().getDisplayMetrics().density;
        paint.setColor(Color.YELLOW);
        paint.setStrokeWidth(dot / 3);
        double[][] p = points();
        if (Outline.possible(p)) {
            double[] before = null;
            for (int x = 0; x < w; x += 4) {
                double[] now = Outline.at(p, (double) x / w);
                if (now != null && before != null) {
                    for (int side = 0; side < 2; side++) {
                        canvas.drawLine(x - 4, (float) (before[side] * h), x, (float) (now[side] * h), paint);
                    }
                }
                before = now;
            }
        }
        for (double[] at : p) {
            canvas.drawCircle((float) (at[0] * w), (float) (at[1] * h), dot, paint);
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        double x = Math.max(0, Math.min(1, event.getX() / getWidth()));
        double y = Math.max(0, Math.min(1, event.getY() / getHeight()));
        if (event.getAction() == MotionEvent.ACTION_DOWN) {
            getParent().requestDisallowInterceptTouchEvent(true);
            if (POINTS.size() < Outline.POINTS) {
                held = POINTS.size();
                POINTS.add(new double[] {x, y});
            } else {
                held = nearest(x, y);
            }
        }
        if (held >= 0) {
            POINTS.set(held, new double[] {x, y});
        }
        if (event.getAction() == MotionEvent.ACTION_UP) {
            performClick();
        }
        if (event.getAction() == MotionEvent.ACTION_UP || event.getAction() == MotionEvent.ACTION_CANCEL) {
            held = -1;
            // Not before: what the screen says then can move this picture, and the point under the finger with it.
            changed.run();
        }
        invalidate();
        return true;
    }

    /** A finger is on a point. */
    boolean touched() {
        return held >= 0;
    }

    private int nearest(double x, double y) {
        int best = 0;
        double least = Double.MAX_VALUE;
        for (int i = 0; i < POINTS.size(); i++) {
            double far = Math.hypot((POINTS.get(i)[0] - x) * getWidth(), (POINTS.get(i)[1] - y) * getHeight());
            if (far < least) {
                least = far;
                best = i;
            }
        }
        return best;
    }

    @Override
    public boolean performClick() {
        return super.performClick();
    }
}
