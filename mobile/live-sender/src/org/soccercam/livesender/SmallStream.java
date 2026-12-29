package org.soccercam.livesender;

import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaCodecList;
import android.media.MediaFormat;
import java.io.IOException;
import java.nio.ByteBuffer;

/** Opens the camera's small stream on the phone and hands out its pictures in grey, until told to stop. */
final class SmallStream {
    private SmallStream() {}

    /** Returns when `to` has had enough; throws when the camera or the video chip fails. */
    static void read(RtspSource from, Scout.Pictures to) throws IOException {
        MediaCodec decoder = null;
        try {
            from.open();
            boolean needKey = true;
            while (true) {
                for (Frame frame : from.read()) {
                    if (!frame.video || needKey && !frame.key || from.headers.sps == null || from.headers.pps == null) {
                        continue;
                    }
                    if (decoder == null) {
                        decoder = decoder(from.headers);
                    }
                    int index = decoder.dequeueInputBuffer(200_000);
                    needKey = index < 0;
                    if (index >= 0) {
                        byte[] data = StartCodes.fromLengths(frame.data);
                        ByteBuffer in = decoder.getInputBuffer(index);
                        in.clear();
                        in.put(data);
                        decoder.queueInputBuffer(index, 0, data.length, frame.timeMs * 1000, 0);
                    }
                    if (!drain(decoder, to)) {
                        return;
                    }
                }
            }
        } catch (IllegalStateException | java.nio.BufferOverflowException e) {
            throw new IOException("The phone can't open the camera's small stream", e);
        } finally {
            if (decoder != null) {
                decoder.release();
            }
            from.close();
        }
    }

    private static boolean drain(MediaCodec decoder, Scout.Pictures to) throws IOException {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        for (int index; (index = decoder.dequeueOutputBuffer(info, 0)) != MediaCodec.INFO_TRY_AGAIN_LATER; ) {
            if (index < 0) {
                continue;
            }
            boolean more = true;
            long timeMs = info.presentationTimeUs / 1000;
            if (info.size > 0 && to.wanted(timeMs)) {
                Image image = decoder.getOutputImage(index);
                if (image == null) {
                    throw new IOException("The phone does not hand out the small stream's pictures");
                }
                Image.Plane grey = image.getPlanes()[0];
                ByteBuffer pixels = grey.getBuffer();
                pixels.position(image.getCropRect().top * grey.getRowStride() + image.getCropRect().left);
                more = to.picture(pixels, grey.getRowStride(), image.getCropRect().width(), image.getCropRect().height(), timeMs);
            }
            decoder.releaseOutputBuffer(index, false);
            if (!more) {
                return false;
            }
        }
        return true;
    }

    private static MediaCodec decoder(Relay.Headers source) throws IOException {
        PictureSize size = PictureSize.of(source.sps, source.hevc);
        MediaFormat in = MediaFormat.createVideoFormat(source.hevc ? "video/hevc" : "video/avc", size.width, size.height);
        String name = new MediaCodecList(MediaCodecList.REGULAR_CODECS).findDecoderForFormat(in);
        if (name == null) {
            throw new IOException("This phone can't open a " + size.width + "x" + size.height + " picture");
        }
        in.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        if (source.hevc) {
            in.setByteBuffer("csd-0", StartCodes.header(source.vps, source.sps, source.pps));
        } else {
            in.setByteBuffer("csd-0", StartCodes.header(source.sps));
            in.setByteBuffer("csd-1", StartCodes.header(source.pps));
        }
        MediaCodec decoder = MediaCodec.createByCodecName(name);
        try {
            decoder.configure(in, null, null, 0);
            decoder.start();
        } catch (IllegalArgumentException | IllegalStateException e) {
            decoder.release();
            throw new IOException("The phone's video chip refused the small stream", e);
        }
        return decoder;
    }
}
