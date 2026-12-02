#!/usr/bin/python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Use one inherited tiled Vulkan DMA-BUF as a VAAPI input without mapping its pixels."""
import os
import sys
import gi

for component in ("Gst", "GstVideo", "GstAllocators", "GstApp"):
    gi.require_version(component, "1.0")
from gi.repository import Gst, GstVideo, GstAllocators, GstApp  # noqa: E402

fd, width, height, offset, stride = map(int, sys.argv[1:])
Gst.init(None)
pipeline = Gst.parse_launch(
    'appsrc name=source format=time ! vapostproc name=vpp ! '
    'video/x-raw(memory:VAMemory),format=NV12 ! vah264lpenc name=encoder '
    'b-frames=0 rate-control=cqp ! h264parse ! '
    'video/x-h264,stream-format=byte-stream,alignment=au ! appsink name=encoded sync=false'
)
source = pipeline.get_by_name("source")
vpp = pipeline.get_by_name("vpp")
encoder = pipeline.get_by_name("encoder")
encoded = pipeline.get_by_name("encoded")
assert isinstance(source, GstApp.AppSrc) and isinstance(encoded, GstApp.AppSink)
assert vpp.get_property("device-path") == encoder.get_property("device-path") == "/dev/dri/renderD128"
source.set_caps(Gst.Caps.from_string(
    "video/x-raw(memory:DMABuf),format=DMA_DRM,drm-format=AR24:0x0100000000000002,"
    f"width={width},height={height},framerate=30/1,colorimetry=sRGB"
))
size = os.lseek(fd, 0, os.SEEK_END)
os.lseek(fd, 0, os.SEEK_SET)
allocator = GstAllocators.DmaBufAllocator.new()
buffer = Gst.Buffer.new()
memory = GstAllocators.DmaBufAllocator.alloc(allocator, fd, size)
assert memory is not None
buffer.append_memory(memory)
assert GstVideo.buffer_add_video_meta_full(
    buffer, GstVideo.VideoFrameFlags.NONE, GstVideo.VideoFormat.BGRA, width, height, 1,
    [offset, 0, 0, 0], [stride, 0, 0, 0],
) is not None
buffer.pts = 0
buffer.duration = Gst.SECOND // 30
try:
    assert pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
    assert source.push_buffer(buffer) == Gst.FlowReturn.OK
    assert source.end_of_stream() == Gst.FlowReturn.OK
    sample = encoded.try_pull_sample(3 * Gst.SECOND)
    if sample is None:
        message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
        raise RuntimeError(message.parse_error() if message else "VAAPI encoder did not output a sample")
    for element, pad_name, required in ((vpp, "sink", "memory:DMABuf"), (encoder, "sink", "memory:VAMemory")):
        pad = element.get_static_pad(pad_name)
        assert pad.get_current_caps().get_features(0).contains(required)
    bitstream = sample.get_buffer()
    data = bitstream.extract_dup(0, bitstream.get_size())
    assert len(data) > 16 and data.startswith(b"\x00\x00\x00\x01")
    print(f"VAAPI_EXPORT_WIDTH={width} HEIGHT={height} H264_BYTES={len(data)}")
finally:
    pipeline.set_state(Gst.State.NULL)
