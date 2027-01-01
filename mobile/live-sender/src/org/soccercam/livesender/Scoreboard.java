package org.soccercam.livesender;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.opengl.GLES20;
import android.opengl.GLUtils;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

/**
 * Draws the score over the top left corner of a picture that is being encoded. Its picture is made only when the score
 * changes; otherwise it costs one small rectangle. Used on the cut-out's graphics thread only.
 */
final class Scoreboard {
    private static final String VERTEX = "attribute vec4 p; attribute vec2 t; varying vec2 v;"
            + "void main() { gl_Position = p; v = t; }";
    private static final String FRAGMENT = "precision mediump float; uniform sampler2D s; varying vec2 v;"
            + "void main() { gl_FragColor = texture2D(s, v); }";
    /** Sizes on a picture 1920 wide; on others in proportion. */
    private static final int WIDE = 1920;
    private static final int LEFT = 48;
    private static final int TOP = 40;
    private static final int HIGH = 76;
    private static final int LETTERS = 42;
    private static final int DIGITS = 52;
    private static final int ROOM = 22;
    private static final int CELL = 64;
    private static final int GAP = 18;

    private final int width;
    private final int height;
    private final FloatBuffer at = floats(8);
    private final FloatBuffer whole = floats(8);
    private int program;
    private int texture;
    private Score.Board drawn;

    Scoreboard(int width, int height) {
        this.width = width;
        this.height = height;
        // The bitmap's first row is its top.
        whole.put(new float[] {0, 1, 1, 1, 0, 0, 1, 0}).position(0);
    }

    void draw(Score.Board board) {
        if (program == 0) {
            program = CutOut.program(VERTEX, FRAGMENT);
            int[] id = new int[1];
            GLES20.glGenTextures(1, id, 0);
            texture = id[0];
        }
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texture);
        if (!board.same(drawn)) {
            Bitmap picture = picture(board, width);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, picture, 0);
            // On whole pixels, so that the letters stay sharp.
            float left = Math.round((float) LEFT * width / WIDE) * 2f / width - 1;
            float top = 1 - Math.round((float) TOP * width / WIDE) * 2f / height;
            float right = left + picture.getWidth() * 2f / width;
            float bottom = top - picture.getHeight() * 2f / height;
            at.put(new float[] {left, bottom, right, bottom, left, top, right, top}).position(0);
            picture.recycle();
            drawn = board;
        }
        GLES20.glUseProgram(program);
        GLES20.glEnable(GLES20.GL_BLEND);
        // Android's bitmaps hold colours already multiplied by how solid they are.
        GLES20.glBlendFunc(GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA);
        CutOut.points(program, "p", at);
        CutOut.points(program, "t", whole);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
        GLES20.glDisable(GLES20.GL_BLEND);
    }

    /** "Flash 2 1 Fairport" in one row: the names on dark, the goals dark on white. */
    private static Bitmap picture(Score.Board board, int videoWidth) {
        float s = (float) videoWidth / WIDE;
        Paint letters = ink(LETTERS * s, 0xffffffff);
        Paint digits = ink(DIGITS * s, 0xff0f0f12);
        String ours = String.valueOf(board.usGoals);
        String theirs = String.valueOf(board.themGoals);
        float names = ROOM * s;
        float first = names + letters.measureText(board.us) + ROOM * s;
        float cell = Math.max(CELL * s, Math.max(digits.measureText(ours), digits.measureText(theirs)) + ROOM * s);
        float second = first + cell + GAP * s;
        float after = second + cell + ROOM * s;
        int wide = (int) Math.ceil(after + letters.measureText(board.them) + ROOM * s);
        int high = Math.round(HIGH * s);
        Bitmap bitmap = Bitmap.createBitmap(wide, high, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(bitmap);
        Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
        fill.setColor(0xe60f0f12);
        canvas.drawRoundRect(new RectF(0, 0, wide, high), 10 * s, 10 * s, fill);
        fill.setColor(0xffffffff);
        float edge = 6 * s;
        for (float from : new float[] {first, second}) {
            canvas.drawRect(from, edge, from + cell, high - edge, fill);
        }
        canvas.drawText(board.us, names, middle(letters, high), letters);
        canvas.drawText(board.them, after, middle(letters, high), letters);
        digits.setTextAlign(Paint.Align.CENTER);
        canvas.drawText(ours, first + cell / 2, middle(digits, high), digits);
        canvas.drawText(theirs, second + cell / 2, middle(digits, high), digits);
        return bitmap;
    }

    private static Paint ink(float size, int color) {
        Paint ink = new Paint(Paint.ANTI_ALIAS_FLAG);
        ink.setTypeface(Look.condensed());
        ink.setTextSize(size);
        ink.setColor(color);
        return ink;
    }

    /** The line that letters stand on, so that capitals and digits are in the middle. */
    private static float middle(Paint ink, int high) {
        android.graphics.Rect capital = new android.graphics.Rect();
        ink.getTextBounds("H", 0, 1, capital);
        return (high + capital.height()) / 2f;
    }

    private static FloatBuffer floats(int count) {
        return ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }
}
