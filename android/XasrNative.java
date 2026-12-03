package com.fan.shuatiku;

import android.content.Context;

/**
 * X-ASR 端侧推理框架（Rust）的 JNI 桥，对应 crates/xasr-jni。
 *
 * <p><b>包名/类名可改</b>：原生符号在编译 .so 时按环境变量 {@code XASR_JNI_PACKAGE} /
 * {@code XASR_JNI_CLASS} 生成（默认即 {@code com.fan.shuatiku.XasrNative}）。
 * 换包名时：改本文件首行 {@code package} 与类名，再设同名变量重编 .so 即可。
 *
 * <p>所有方法都是同步阻塞的，调用方必须放到后台线程（录音采集线程除外，feed 很快）。
 * 句柄语义：{@link #create} 返回非 0 即成功，必须配对 {@link #destroy}。
 * 同一个句柄可以连续跑多段音频，{@link #buildTrack} 每次开头自动 reset。
 */
public final class XasrNative {

    private static volatile boolean sLoaded = false;
    private static volatile String sLoadError = null;

    private XasrNative() { }

    /** 加载 libxasr_jni.so 与 ORT。成功返回 null，失败返回原因。 */
    public static synchronized String ensureLoaded(Context ctx) {
        if (sLoaded) return null;
        if (sLoadError != null) return sLoadError;
        try {
            System.loadLibrary("xasr_jni");
            String r = initOrt(ortLibPath(ctx));
            if (r == null || !"ok".equals(r)) {
                sLoadError = "ORT 初始化失败: " + r;
                return sLoadError;
            }
            sLoaded = true;
            return null;
        } catch (Throwable t) {
            sLoadError = "加载 libxasr_jni 失败: " + t;
            return sLoadError;
        }
    }

    public static boolean available() {
        return sLoaded;
    }

    /**
     * ORT 的绝对路径。extractNativeLibs=false 时 nativeLibraryDir 可能是空目录，
     * 这种情况退回库名，交给动态加载器从 APK 里解析。
     */
    public static String ortLibPath(Context ctx) {
        String abs = ctx.getApplicationInfo().nativeLibraryDir + "/libonnxruntime.so";
        return new java.io.File(abs).isFile() ? abs : "libonnxruntime.so";
    }

    /**
     * 建会话。返回 0 表示失败（原因见 logcat tag {@code xasr-jni}），失败时不要调 destroy。
     *
     * @param modelDir 含 encoder.onnx / decoder.onnx / joiner.onnx / tokens.txt 的目录
     * @param ortLib   {@link #ortLibPath}
     * @param threads  &lt;=0 表示自适应（在线核数/2，夹在 3..6）
     * @param batch    joiner 批大小，建议 8
     * @param spin     自旋等待，端侧建议 true
     */
    public static native long create(String modelDir, String ortLib, int threads, int batch, boolean spin);

    /** 流式喂 PCM（16kHz 单声道 float[-1,1]），返回当前整句文本。 */
    public static native String feed(long handle, float[] pcm);

    /** 收尾，吐出最后一句。 */
    public static native String finish(long handle);

    /** 整段生成字幕轨，返回 JSON: [{"s":秒,"e":秒,"t":文本}, ...] */
    public static native String buildTrack(long handle, float[] pcm, int maxChars);

    /** 进度回调：每推进约 2 秒音频调一次；返回 false 立即中止识别（取消用）。 */
    public interface ProgressCb {
        boolean onProgress(int done, int total);
    }

    /** 同 buildTrack，但按实际解码进度回调，用于前台进度条。 */
    public static native String buildTrackCb(long handle, float[] pcm, int maxChars, ProgressCb cb);

    /** 字幕换行：推进当前句起点，保留 encoder/decoder 状态。 */
    public static native void cut(long handle);

    /** 开关大核亲和（在 create 之前调用才生效）。返回上一状态。 */
    public static native boolean setPinAffinity(boolean on);

    public static native void reset(long handle);

    public static native void destroy(long handle);

    private static native String initOrt(String ortLibPath);
}
