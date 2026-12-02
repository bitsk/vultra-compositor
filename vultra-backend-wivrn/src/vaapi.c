// SPDX-License-Identifier: GPL-3.0-or-later
#include <gst/allocators/gstdmabuf.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/video/video-info-dma.h>
#include <gst/video/video.h>
#define GST_USE_UNSTABLE_API
#include <fcntl.h>
#include <gst/va/gstvaallocator.h>
#include <unistd.h>
#include <va/va.h>

typedef struct {
    GstElement *pipeline;
    GstAppSrc *source;
    GstAppSink *sink;
    GstAllocator *allocator;
    guint width, height, rate;
    guint64 index, converted, encoded;
    GMutex lock;
    GCond completed;
    gboolean failed;
} Stream;

// Wait on the converted VA surface before releasing its Vulkan source slot.
static GstPadProbeReturn converted(GstPad *pad, GstPadProbeInfo *info, gpointer data) {
    (void)pad;
    Stream *s = data;
    GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER(info);
    GstVaDisplay *display = gst_va_buffer_peek_display(buffer);
    VASurfaceID surface = gst_va_buffer_get_surface(buffer);
    gboolean ok = display && surface != VA_INVALID_SURFACE &&
                  vaSyncSurface(gst_va_display_get_va_dpy(display), surface) == VA_STATUS_SUCCESS;
    g_mutex_lock(&s->lock);
    s->failed |= !ok;
    ++s->converted;
    g_cond_signal(&s->completed);
    g_mutex_unlock(&s->lock);
    return ok ? GST_PAD_PROBE_OK : GST_PAD_PROBE_DROP;
}

void vultra_va_close(Stream *s) {
    if (s->pipeline)
        gst_element_set_state(s->pipeline, GST_STATE_NULL);
    gst_clear_object(&s->source);
    gst_clear_object(&s->sink);
    gst_clear_object(&s->allocator);
    gst_clear_object(&s->pipeline);
    g_cond_clear(&s->completed);
    g_mutex_clear(&s->lock);
    g_free(s);
}

Stream *vultra_va_open(guint width, guint height, guint rate, guint64 modifier, gboolean hevc,
                       char **error) {
    GError *err = NULL;
    if (!gst_init_check(NULL, NULL, &err)) {
        *error = g_strdup(err->message);
        g_error_free(err);
        return NULL;
    }
    const char *codec = hevc ? "h265" : "h264";
    gchar *desc = g_strdup_printf(
        "appsrc name=input format=time ! vapostproc name=vpp ! "
        "video/x-raw(memory:VAMemory),format=NV12 ! va%slpenc b-frames=0 rate-control=cqp ! "
        "%sparse ! video/x-%s,stream-format=byte-stream,alignment=au ! appsink name=output "
        "sync=false async=false enable-last-sample=false",
        codec, codec, codec);
    Stream *s = g_new0(Stream, 1);
    g_mutex_init(&s->lock);
    g_cond_init(&s->completed);
    s->pipeline = gst_parse_launch(desc, &err);
    g_free(desc);
    if (err) {
        *error = g_strdup(err->message);
        g_error_free(err);
        vultra_va_close(s);
        return NULL;
    }
    s->source = GST_APP_SRC(gst_bin_get_by_name(GST_BIN(s->pipeline), "input"));
    s->sink = GST_APP_SINK(gst_bin_get_by_name(GST_BIN(s->pipeline), "output"));
    GstElement *vpp = gst_bin_get_by_name(GST_BIN(s->pipeline), "vpp");
    GstPad *pad = gst_element_get_static_pad(vpp, "src");
    gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER, converted, s, NULL);
    gst_object_unref(pad);
    gst_object_unref(vpp);
    s->allocator = gst_dmabuf_allocator_new();
    s->width = width;
    s->height = height;
    s->rate = rate;
    gchar *format =
        gst_video_dma_drm_fourcc_to_string(GST_MAKE_FOURCC('A', 'R', '2', '4'), modifier);
    GstCaps *caps = gst_caps_new_simple(
        "video/x-raw", "format", G_TYPE_STRING, "DMA_DRM", "drm-format", G_TYPE_STRING, format,
        "width", G_TYPE_INT, (int)width, "height", G_TYPE_INT, (int)height, "framerate",
        GST_TYPE_FRACTION, rate, 1, "colorimetry", G_TYPE_STRING, "sRGB", NULL);
    g_free(format);
    gst_caps_set_features(caps, 0, gst_caps_features_new("memory:DMABuf", NULL));
    gst_app_src_set_caps(s->source, caps);
    gst_caps_unref(caps);
    if (gst_element_set_state(s->pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        *error = g_strdup("cannot start VA pipeline");
        vultra_va_close(s);
        return NULL;
    }
    return s;
}

static int pull(Stream *s, GstClockTime timeout, void *writer,
                int (*emit)(void *, const guint8 *, gsize), char **error);

// The only mapped object is the compressed access unit.
int vultra_va_encode(Stream *s, int fd, gsize size, guint offset, gint stride, void *writer,
                     int (*emit)(void *, const guint8 *, gsize), char **error) {
    int copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (copy < 0) {
        *error = g_strdup("duplicate DMA-BUF failed");
        return 0;
    }
    GstMemory *mem = gst_dmabuf_allocator_alloc(s->allocator, copy, size);
    if (!mem) {
        close(copy);
        *error = g_strdup("import DMA-BUF failed");
        return 0;
    }
    GstBuffer *in = gst_buffer_new();
    gst_buffer_append_memory(in, mem);
    gsize offsets[GST_VIDEO_MAX_PLANES] = {offset};
    gint strides[GST_VIDEO_MAX_PLANES] = {stride};
    if (!gst_buffer_add_video_meta_full(in, 0, GST_VIDEO_FORMAT_BGRA, s->width, s->height, 1,
                                        offsets, strides)) {
        gst_buffer_unref(in);
        *error = g_strdup("attach video plane metadata failed");
        return 0;
    }
    GST_BUFFER_PTS(in) = gst_util_uint64_scale(s->index, GST_SECOND, s->rate);
    GST_BUFFER_DURATION(in) =
        gst_util_uint64_scale(++s->index, GST_SECOND, s->rate) - GST_BUFFER_PTS(in);
    if (gst_app_src_push_buffer(s->source, in) != GST_FLOW_OK) {
        *error = g_strdup("VA pipeline rejected input");
        return 0;
    }
    gint64 deadline = g_get_monotonic_time() + 3 * G_TIME_SPAN_SECOND;
    g_mutex_lock(&s->lock);
    while (s->converted < s->index && !s->failed) {
        if (!g_cond_wait_until(&s->completed, &s->lock, deadline))
            break;
    }
    gboolean done = s->converted == s->index && !s->failed;
    g_mutex_unlock(&s->lock);
    if (!done) {
        *error = g_strdup("VA conversion completion fence failed or timed out");
        return 0;
    }
    return pull(s, 0, writer, emit, error);
}

static int pull(Stream *s, GstClockTime timeout, void *writer,
                int (*emit)(void *, const guint8 *, gsize), char **error) {
    GstSample *sample = gst_app_sink_try_pull_sample(s->sink, timeout);
    if (!sample && !timeout)
        return 1;
    if (!sample) {
        GstBus *bus = gst_element_get_bus(s->pipeline);
        GstMessage *msg = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
        if (msg) {
            GError *err = NULL;
            gst_message_parse_error(msg, &err, NULL);
            *error = g_strdup(err->message);
            g_error_free(err);
            gst_message_unref(msg);
        } else
            *error = g_strdup("VA access unit timed out");
        gst_object_unref(bus);
        return 0;
    }
    GstBuffer *au = gst_sample_get_buffer(sample);
    GstMapInfo map = GST_MAP_INFO_INIT;
    int ok = 0;
    if (gst_buffer_map(au, &map, GST_MAP_READ)) {
        ok = emit(writer, map.data, map.size);
        gst_buffer_unmap(au, &map);
    }
    gst_sample_unref(sample);
    s->encoded++;
    if (!ok)
        *error = g_strdup("write compressed access unit failed");
    return ok;
}

int vultra_va_finish(Stream *s, void *writer, int (*emit)(void *, const guint8 *, gsize),
                     char **error) {
    if (gst_app_src_end_of_stream(s->source) != GST_FLOW_OK) {
        *error = g_strdup("cannot drain VA encoder");
        return 0;
    }
    while (s->encoded < s->index) {
        if (!pull(s, 3 * GST_SECOND, writer, emit, error))
            return 0;
    }
    return 1;
}

void vultra_va_free(char *message) { g_free(message); }
