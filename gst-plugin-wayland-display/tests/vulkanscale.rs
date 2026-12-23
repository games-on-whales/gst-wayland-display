//! `vulkanscale`: negotiation maths with no GPU, and GPU-gated runs through a real Vulkan
//! encoder while the producer changes size under a fixed output size.
//!
//! The GPU tests assert on the size of the image in every buffer the scaler hands the
//! encoder, which is what the encoder reads, and that the encoder keeps producing frames.
//!
//! The source is `waylanddisplaysrc vulkan=true`, not
//! `videotestsrc ! vulkanupload ! vulkancolorconvert`: a generic
//! `GstVulkanImageBufferPool` hands out one single-plane image per plane, and
//! `gst_vulkan_video_image_create_view` returns NULL for any buffer with more than one
//! memory, so that chain aborts inside `gst_vulkan_encoder_encode` (`pic->in_buffer &&
//! pic->img_view`) with or without this element. Only the producer's single multiplanar
//! `VIDEO_ENCODE_SRC` image can feed these encoders at all.
//!
//! None of these tests changes the encoder's own size mid-stream: a size change at the
//! encoder needs encoder-side handling that GStreamer 1.28's Vulkan encoders lack, and is
//! outside this element.

use gst::prelude::*;
use gst_video::prelude::*;
use std::sync::{Arc, Mutex, Once};
use std::time::Instant;
use waylanddisplaycore::utils::vulkan_nv12::render_node_minor;
use waylanddisplaycore::utils::vulkan_scale::frame_size;
use waylanddisplaycore::utils::vulkan_share::VulkanShare;

static INIT: Once = Once::new();

fn init() {
    INIT.call_once(|| {
        gst::init().expect("gst init");
        gstwaylanddisplaysrc::plugin_register_static().expect("register plugin");
        ensure_runtime_dir();
    });
}

fn ensure_runtime_dir() {
    use std::os::unix::fs::PermissionsExt;
    let ok = std::env::var_os("XDG_RUNTIME_DIR")
        .map(|d| std::path::Path::new(&d).is_dir())
        .unwrap_or(false);
    if !ok {
        let dir = std::env::temp_dir().join(format!("wlrun-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create XDG_RUNTIME_DIR");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).ok();
        unsafe { std::env::set_var("XDG_RUNTIME_DIR", &dir) };
    }
}

fn render_node_for(drivers: &[&str]) -> Option<String> {
    // ci/harness.sh pins the GPU under test; honour it so a multi-GPU host validates each.
    let selected =
        std::env::var_os("VULKAN_ENC_NODE").or_else(|| std::env::var_os("NV12_TEST_NODE"));
    for e in std::fs::read_dir("/dev/dri").ok()?.flatten() {
        if selected
            .as_ref()
            .is_some_and(|node| e.path() != std::path::Path::new(node))
        {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("renderD") {
            continue;
        }
        let drv = std::fs::read_to_string(format!("/sys/class/drm/{name}/device/uevent"))
            .ok()
            .and_then(|s| {
                s.lines()
                    .find_map(|l| l.strip_prefix("DRIVER=").map(str::to_owned))
            })
            .unwrap_or_default();
        if drivers.contains(&drv.as_str()) {
            return Some(format!("/dev/dri/{name}"));
        }
    }
    None
}

/// The Vulkan video element `vulkan<codec><role>` (`kind` is e.g. `h264enc`, `h265dec`) on
/// the GPU behind `node`. GStreamer gives only the first Vulkan device the plain name; the
/// others register as `vulkan<codec>device<N><role>`, with the device name at the end of
/// the long name, so on a multi-GPU host the plain element may be on another GPU or absent.
fn vulkan_element(kind: &str, node: &str) -> Option<String> {
    let card = node.rsplit('/').next()?;
    let vendor = match std::fs::read_to_string(format!("/sys/class/drm/{card}/device/vendor"))
        .ok()?
        .trim()
    {
        "0x10de" => "NVIDIA",
        "0x1002" => "AMD",
        "0x8086" => "Intel",
        _ => return None,
    };
    let (codec, role) = kind.split_at(kind.len().checked_sub(3)?);
    let prefix = format!("vulkan{codec}");
    gst::ElementFactory::factories_with_type(gst::ElementFactoryType::ANY, gst::Rank::NONE)
        .into_iter()
        .filter(|f| {
            let name = f.name();
            let Some(index) = name
                .strip_prefix(prefix.as_str())
                .and_then(|n| n.strip_suffix(role))
            else {
                return false;
            };
            index.is_empty()
                || index
                    .strip_prefix("device")
                    .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .find(|f| {
            f.metadata(gst::ELEMENT_METADATA_LONGNAME)
                .is_some_and(|l| l.contains(&format!(" on {vendor}")))
        })
        .map(|f| f.name().to_string())
}

macro_rules! skip {
    ($($a:tt)*) => {{ eprintln!("skip: {}", format!($($a)*)); return; }};
}

// ── GPU-free: the element and its negotiation ────────────────────────────────

#[test]
fn element_is_registered_with_the_vulkan_image_caps() {
    init();
    let el = gst::ElementFactory::make("vulkanscale")
        .build()
        .expect("vulkanscale must be registered by plugin_init");
    let tmpl = el
        .pad_template("sink")
        .expect("sink pad template")
        .caps()
        .to_string();
    assert!(tmpl.contains("memory:VulkanImage"), "{tmpl}");
    assert!(tmpl.contains("NV12"), "{tmpl}");
    assert!(tmpl.contains("P010_10LE"), "{tmpl}");
}

#[test]
fn defaults_are_bilinear_and_no_negotiated_size() {
    init();
    let el = gst::ElementFactory::make("vulkanscale").build().unwrap();
    assert_eq!(el.property::<i32>("current-width"), 0);
    assert_eq!(el.property::<i32>("current-height"), 0);
    // `method` round-trips through its nick, which is how a pipeline description sets it.
    el.set_property_from_str("method", "nearest");
    el.set_property_from_str("method", "bilinear");
}

/// The src pad must offer any size for a fixed sink size — that freedom is what lets a
/// downstream capsfilter pick a rung.
#[test]
fn src_caps_query_frees_the_size() {
    init();
    let el = gst::ElementFactory::make("vulkanscale").build().unwrap();
    let src = el.static_pad("src").unwrap();
    let caps = src.query_caps(None);
    let s = caps.structure(0).expect("a structure");
    assert!(
        s.get::<gst::IntRange<i32>>("width").is_ok(),
        "width should be a range, got {caps}"
    );
    assert!(
        s.get::<gst::IntRange<i32>>("height").is_ok(),
        "height should be a range, got {caps}"
    );
}

/// …and a downstream filter must be able to pin it, which is the rung actually taking
/// effect.
#[test]
fn src_caps_query_honours_a_downstream_filter() {
    init();
    let el = gst::ElementFactory::make("vulkanscale").build().unwrap();
    let src = el.static_pad("src").unwrap();
    let filter = gst::Caps::builder("video/x-raw")
        .features(["memory:VulkanImage"])
        .field("format", "NV12")
        .field("width", 1280i32)
        .field("height", 720i32)
        .build();
    let caps = src.query_caps(Some(&filter));
    let s = caps.structure(0).expect("a structure");
    assert_eq!(s.get::<i32>("width").unwrap(), 1280, "{caps}");
    assert_eq!(s.get::<i32>("height").unwrap(), 720, "{caps}");
}

/// What `vulkanscale` settles on between `input` and a capsfilter with `downstream`, or None
/// when it refuses the input.
fn negotiate(input: &str, downstream: &str) -> Option<gst::Caps> {
    init();
    let vk = |fields: &str| format!("video/x-raw(memory:VulkanImage),{fields}");
    let pipeline = gst::parse::launch(&format!(
        "vulkanscale name=scale ! capsfilter caps=\"{}\" ! fakesink",
        vk(downstream)
    ))
    .expect("parse")
    .downcast::<gst::Pipeline>()
    .unwrap();
    let scale = pipeline.by_name("scale").unwrap();
    pipeline.set_state(gst::State::Paused).expect("paused");
    let caps: gst::Caps = vk(&format!("{input},framerate=60/1")).parse().unwrap();
    let sink = scale.static_pad("sink").unwrap();
    sink.send_event(gst::event::StreamStart::new("t"));
    let accepted = sink.send_event(gst::event::Caps::new(&caps));
    let out = scale.static_pad("src").unwrap().current_caps();
    let _ = pipeline.set_state(gst::State::Null);
    if accepted { out } else { None }
}

#[test]
fn nv12_negotiates_to_p010_for_a_p010_only_peer() {
    let out = negotiate(
        "format=NV12,width=1920,height=1080,colorimetry=bt709",
        "format=P010_10LE,width=1280,height=720",
    )
    .expect("NV12 input must be accepted when downstream takes only P010");
    let s = out.structure(0).unwrap();
    assert_eq!(s.get::<&str>("format").unwrap(), "P010_10LE", "{out}");
    assert_eq!(s.get::<&str>("colorimetry").unwrap(), "bt709", "{out}");
    assert_eq!(s.get::<i32>("width").unwrap(), 1280, "{out}");
    assert_eq!(s.get::<i32>("height").unwrap(), 720, "{out}");
}

#[test]
fn the_input_format_is_kept_when_the_peer_takes_both() {
    for format in ["NV12", "P010_10LE"] {
        for peer in ["{NV12,P010_10LE}", "{P010_10LE,NV12}"] {
            let out = negotiate(
                &format!("format={format},width=1920,height=1080"),
                &format!("format={peer}"),
            )
            .unwrap_or_else(|| panic!("{format} into {peer} was refused"));
            let s = out.structure(0).unwrap();
            assert_eq!(s.get::<&str>("format").unwrap(), format, "{peer}: {out}");
        }
    }
}

/// The caps `pad` of `element` answers in `description`, asked for 1080p in `formats`.
fn query_formats(description: &str, element: &str, pad: &str, formats: [&str; 2]) -> Vec<String> {
    init();
    let bin = gst::parse::bin_from_description(description, false).expect("parse");
    let filter: gst::Caps = formats
        .map(|f| format!("video/x-raw(memory:VulkanImage),format={f},width=1920,height=1080"))
        .join(";")
        .parse()
        .unwrap();
    let pad = bin.by_name(element).unwrap().static_pad(pad).unwrap();
    let caps = pad.query_caps(Some(&filter));
    caps.iter()
        .map(|s| s.get::<String>("format").unwrap())
        .collect()
}

/// `waylanddisplaysrc` offers both formats, NV12 first. In front of a P010 encoder it must
/// send its own P010, or HDR silently becomes SDR. A capsfilter sorts what it passes on by
/// the source's list, so the answer may not name NV12 at all.
#[test]
fn a_source_with_both_formats_is_asked_for_the_one_downstream_takes() {
    let vk = "video/x-raw(memory:VulkanImage)";
    for size in ["width=1280,height=720", "width=1920,height=1080"] {
        for front in [
            "vulkanscale name=q".into(),
            format!("capsfilter name=q caps={vk} ! vulkanscale"),
        ] {
            let bin = format!("{front} ! capsfilter caps={vk},format=P010_10LE,{size} ! fakesink");
            let formats = query_formats(&bin, "q", "sink", ["NV12", "P010_10LE"]);
            assert_eq!(formats, ["P010_10LE"], "{bin}");
        }
    }
    // The other way round: an NV12 producer in front of a peer that lists P010 first.
    let bin = format!("fakesrc ! capsfilter caps={vk},format=NV12 ! vulkanscale name=q");
    let formats = query_formats(&bin, "q", "src", ["P010_10LE", "NV12"]);
    assert_eq!(formats, ["NV12"], "{bin}");
}

#[test]
fn p010_to_nv12_and_pq_nv12_are_refused() {
    let size = "width=1920,height=1080";
    let out = negotiate(&format!("format=P010_10LE,{size}"), "format=NV12");
    assert_eq!(out, None, "P010 to NV12 must not negotiate");
    let pq = format!("format=NV12,{size},colorimetry=bt2100-pq");
    let out = negotiate(&pq, "format=P010_10LE");
    assert_eq!(out, None, "NV12 tagged PQ must not become P010");
}

// ── GPU-gated: P010 levels ───────────────────────────────────────────────────

/// Eight vertical patches as (Y, Cb, Cr) 8-bit codes: both ends of the range, and black,
/// white and neutral chroma of the limited range.
const PATCHES: [(u8, u8, u8); 8] = [
    (0, 0, 255),
    (16, 16, 240),
    (64, 90, 128),
    (128, 128, 128),
    (180, 128, 54),
    (235, 240, 16),
    (254, 1, 200),
    (255, 255, 0),
];

/// Fill an NV12 or P010 system-memory frame with [`PATCHES`]. P010 gets the same levels.
fn paint(buf: &mut gst::BufferRef, info: &gst_video::VideoInfo) {
    let mut frame = gst_video::VideoFrameRef::from_buffer_ref_writable(buf, info).unwrap();
    let ten_bit = info.format() == gst_video::VideoFormat::P01010le;
    let w = info.width() as usize;
    for plane in 0..2 {
        let stride = frame.plane_stride()[plane as usize] as usize;
        for row in frame.plane_data_mut(plane).unwrap().chunks_mut(stride) {
            for x in 0..w {
                let (y, cb, cr) = PATCHES[x * 8 / w];
                let code = match (plane, x % 2) {
                    (0, _) => y,
                    (_, 0) => cb,
                    _ => cr,
                };
                if ten_bit {
                    let word = (u16::from(code) * 4) << 6;
                    row[2 * x..2 * x + 2].copy_from_slice(&word.to_le_bytes());
                } else {
                    row[x] = code;
                }
            }
        }
    }
}

/// The largest distance, in 10-bit codes, between a P010 frame and [`PATCHES`] times four.
/// Samples closer than `margin` to a patch edge are left out: a scaled edge is a blend. Every
/// ninth row, which is plenty for vertical patches.
fn worst_error(buf: &gst::BufferRef, info: &gst_video::VideoInfo, margin: usize) -> i32 {
    let frame = gst_video::VideoFrameRef::from_buffer_ref_readable(buf, info).unwrap();
    let (w, h) = (info.width() as usize, info.height() as usize);
    let patch = w / 8;
    let mut worst = 0;
    for plane in 0..2 {
        let stride = frame.plane_stride()[plane as usize] as usize;
        let rows = if plane == 0 { h } else { h / 2 };
        let data = frame.plane_data(plane).unwrap();
        for row in data.chunks(stride).take(rows).step_by(9) {
            for x in (0..w).filter(|x| (margin..patch - margin).contains(&(x % patch))) {
                let (y, cb, cr) = PATCHES[x / patch];
                let code = match (plane, x % 2) {
                    (0, _) => y,
                    (_, 0) => cb,
                    _ => cr,
                };
                let got = u16::from_le_bytes([row[2 * x], row[2 * x + 1]]) >> 6;
                worst = worst.max((i32::from(got) - 4 * i32::from(code)).abs());
            }
        }
    }
    worst
}

/// Put every Vulkan element of `pipeline` on the device `waylanddisplaysrc` makes for `node`:
/// the one `vulkanupload` opens by itself lacks the extensions `vulkanscale` asks for.
/// `vulkanupload` and `vulkandownload` take a device only as the answer to a context query,
/// not from `set_context`. Left alone they share a second device, and nothing then orders an
/// upload before the scaler that reads it. So the `sink` element answers their query.
fn share_device(pipeline: &gst::Pipeline, node: &str) {
    use gstreamer_vulkan::prelude::*;
    let device = VulkanShare::new()
        .ensure_owned_device(render_node_minor(node))
        .expect("a Vulkan device");
    let instance = device.instance().expect("the device's instance");
    // Not upcast: GStreamer looks the field up by its exact type.
    let share = |name: &str, object: gst::glib::SendValue| {
        let mut context = gst::Context::new(name, true);
        context.make_mut().structure_mut().set_value(name, object);
        pipeline.set_context(&context);
        context
    };
    share("gst.vulkan.instance", instance.to_send_value());
    let context = share("gst.vulkan.device", device.to_send_value());
    let sink = pipeline
        .by_name("sink")
        .unwrap()
        .static_pad("sink")
        .unwrap();
    sink.add_probe(gst::PadProbeType::QUERY_DOWNSTREAM, move |_, info| {
        if let Some(query) = info.query_mut()
            && let gst::QueryViewMut::Context(q) = query.view_mut()
            && q.context_type() == "gst.vulkan.device"
        {
            q.set_context(&context);
            return gst::PadProbeReturn::Handled;
        }
        gst::PadProbeReturn::Ok
    });
}

/// Upload [`PATCHES`] in each format and size of `inputs` in turn, ten frames each, and read
/// back what `vulkanscale` makes of them at `to` as P010. The first scaler only turns the
/// upload's image-per-plane frames into the single multiplanar images the real producer
/// sends, at the size of the first input. Returns the frames read back and their worst error.
fn p010_levels(node: &str, inputs: &[(&str, i32, i32)], to: (i32, i32)) -> (usize, i32) {
    let caps = |(format, w, h): (&str, i32, i32)| {
        format!("video/x-raw,format={format},width={w},height={h},framerate=60/1,colorimetry=bt709")
    };
    let pipeline = gst::parse::launch(&format!(
        "videotestsrc name=src is-live=true ! capsfilter name=in caps={} ! vulkanupload \
         ! vulkanscale ! video/x-raw(memory:VulkanImage),width={},height={} \
         ! vulkanscale \
         ! video/x-raw(memory:VulkanImage),format=P010_10LE,width={},height={},colorimetry=bt709 \
         ! vulkandownload ! fakesink name=sink",
        caps(inputs[0]),
        inputs[0].1,
        inputs[0].2,
        to.0,
        to.1
    ))
    .expect("parse")
    .downcast::<gst::Pipeline>()
    .unwrap();
    share_device(&pipeline, node);
    let input = pipeline.by_name("in").unwrap();
    let painted = Arc::new(Mutex::new(0));
    let count = Arc::clone(&painted);
    input
        .static_pad("src")
        .unwrap()
        .add_probe(gst::PadProbeType::BUFFER, move |pad, info| {
            if let Some(gst::PadProbeData::Buffer(b)) = &mut info.data {
                let caps = pad.current_caps().unwrap();
                paint(
                    b.make_mut(),
                    &gst_video::VideoInfo::from_caps(&caps).unwrap(),
                );
                *count.lock().unwrap() += 1;
            }
            gst::PadProbeReturn::Ok
        });
    let scaled = inputs.iter().any(|&(_, w, h)| (w, h) != to);
    let margin = if scaled { 8 } else { 0 };
    let errors = Arc::new(Mutex::new(Vec::<i32>::new()));
    let seen = Arc::clone(&errors);
    pipeline
        .by_name("sink")
        .unwrap()
        .static_pad("sink")
        .unwrap()
        .add_probe(gst::PadProbeType::BUFFER, move |pad, info| {
            if let Some(gst::PadProbeData::Buffer(b)) = &info.data {
                let caps = pad.current_caps().unwrap();
                let info = gst_video::VideoInfo::from_caps(&caps).unwrap();
                assert_eq!(info.format(), gst_video::VideoFormat::P01010le);
                seen.lock().unwrap().push(worst_error(b, &info, margin));
            }
            gst::PadProbeReturn::Ok
        });
    pipeline.set_state(gst::State::Playing).expect("playing");
    let bus = pipeline.bus().unwrap();
    for (i, step) in inputs.iter().enumerate() {
        if i > 0 {
            input.set_property("caps", caps(*step).parse::<gst::Caps>().unwrap());
        }
        *painted.lock().unwrap() = 0;
        let start = Instant::now();
        while *painted.lock().unwrap() < 10 {
            if let Some(msg) = bus.timed_pop(gst::ClockTime::from_mseconds(20))
                && let gst::MessageView::Error(e) = msg.view()
            {
                let _ = pipeline.set_state(gst::State::Null);
                panic!("{step:?}: {}: {:?}", e.error(), e.debug());
            }
            assert!(start.elapsed().as_secs() < 30, "{step:?}: stalled");
        }
    }
    let _ = pipeline.set_state(gst::State::Null);
    let errors = errors.lock().unwrap();
    eprintln!("{inputs:?} -> {to:?}: worst error per frame {errors:?}");
    let worst = *errors.iter().max().expect("no frame came back");
    (errors.len(), worst)
}

/// `vulkanupload` hands a frame on while the GPU may still be writing it. The first frame
/// after a size change is in an image that holds no earlier picture, so a scaler that does not
/// wait for the upload reads zeros there.
#[test]
#[ignore = "needs a GPU with Vulkan H.265 encode; run via ci/harness.sh gpu"]
fn an_uploaded_frame_is_complete_before_it_is_scaled() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    if vulkan_element("h265enc", &node).is_none() {
        skip!("no Vulkan h265 encoder on {node}");
    }
    let inputs = [(1280, 720), (960, 540), (1280, 720)].map(|(w, h)| ("P010_10LE", w, h));
    let (frames, worst) = p010_levels(&node, &inputs, (1280, 720));
    assert!(frames >= 25, "only {frames} frames came through");
    assert!(worst <= 1, "off by {worst} codes");
}

#[test]
#[ignore = "needs a GPU with Vulkan H.265 encode; run via ci/harness.sh gpu"]
fn nv12_levels_survive_the_conversion_to_p010() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    if vulkan_element("h265enc", &node).is_none() {
        skip!("no Vulkan h265 encoder on {node}");
    }
    for (from, to) in [
        ((1280, 720), (1280, 720)),
        ((1920, 1080), (1280, 720)),
        ((1280, 720), (1920, 1080)),
    ] {
        let (_, worst) = p010_levels(&node, &[("NV12", from.0, from.1)], to);
        assert!(worst <= 1, "{from:?} -> {to:?}: off by {worst} codes");
    }
}

/// A session with a P010 output watches a P010 producer, then an NV12 one, then P010 again:
/// each frame is read in its own format and lands on the same levels.
#[test]
#[ignore = "needs a GPU with Vulkan H.265 encode; run via ci/harness.sh gpu"]
fn p010_output_follows_the_input_format() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    if vulkan_element("h265enc", &node).is_none() {
        skip!("no Vulkan h265 encoder on {node}");
    }
    let inputs = ["P010_10LE", "NV12", "P010_10LE"].map(|format| (format, 1280, 720));
    let (frames, worst) = p010_levels(&node, &inputs, (1280, 720));
    assert!(frames >= 25, "only {frames} frames came through");
    assert!(worst <= 1, "off by {worst} codes");
}

// ── GPU-gated: the producer changes size under a fixed-size encoder ──────────

#[derive(Default)]
struct Seen {
    /// Every distinct image size the scaler handed the encoder, in order.
    sizes: Vec<(u32, u32)>,
    /// Buffers out of the scaler, in all and since the last input step.
    buffers: u64,
    since_step: u64,
    /// Encoded frames out of the encoder.
    encoded: u64,
}

/// The sizes reaching the encoder, the encoder's frame rate and its frame count of one
/// [`step_input`] run.
type StepResult = (Vec<(u32, u32)>, f64, u64);

/// The input sizes [`step_input`] walks through: scale down, equal (no GPU work), scale
/// up from a smaller source, and back. This is a streaming server's shared-producer
/// shape: a session at one size watches a producer that another session resizes.
const INPUT_STEPS: [(i32, i32); 4] = [(1920, 1080), (1280, 720), (960, 540), (1920, 1080)];

/// Drive `waylanddisplaysrc ! capsfilter(in) ! vulkanscale ! capsfilter(1280x720) ! enc`
/// and change the `in` capsfilter through `steps` mid-stream, 60 frames each. The encoder
/// never sees a size change, so the test needs nothing from the encoder's own resize
/// handling. The oracle is the size of the image in every buffer the scaler hands the
/// encoder (not its caps), which is what an encoder reads: one at the wrong size is a GPU
/// read past the image's end.
///
/// With `stale_caps` every caps event after the first is dropped at the scaler's sink, so
/// the element keeps believing the launch size while the buffers change: what
/// `interpipesrc` does when it switches producers without a caps event.
fn step_input(
    enc: &str,
    enc_caps: &str,
    node: &str,
    steps: &[(i32, i32)],
    stale_caps: bool,
) -> Result<StepResult, String> {
    let caps = |(w, h): (i32, i32)| {
        gst::Caps::builder("video/x-raw")
            .features(["memory:VulkanImage"])
            .field("format", "NV12")
            .field("width", w)
            .field("height", h)
            .field("framerate", gst::Fraction::new(60, 1))
            .build()
    };
    let (w0, h0) = steps[0];
    let desc = format!(
        "waylanddisplaysrc render-node={node} vulkan=true \
         ! capsfilter name=in caps=video/x-raw\\(memory:VulkanImage\\),format=NV12,width={w0},height={h0},framerate=60/1 \
         ! vulkanscale name=scale \
         ! capsfilter caps=video/x-raw\\(memory:VulkanImage\\),format=NV12,width=1280,height=720 \
         ! {enc} {enc_caps}! fakesink name=sink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .map_err(|e| format!("parse: {e}"))?
        .downcast::<gst::Pipeline>()
        .map_err(|_| "not a pipeline".to_string())?;
    let input = pipeline.by_name("in").unwrap();
    let scale = pipeline.by_name("scale").unwrap();
    let sink = pipeline.by_name("sink").unwrap();
    if stale_caps {
        let first = std::sync::atomic::AtomicBool::new(true);
        scale.static_pad("sink").unwrap().add_probe(
            gst::PadProbeType::EVENT_DOWNSTREAM,
            move |_, info| match &info.data {
                Some(gst::PadProbeData::Event(e)) if e.type_() == gst::EventType::Caps => {
                    if first.swap(false, std::sync::atomic::Ordering::Relaxed) {
                        gst::PadProbeReturn::Ok
                    } else {
                        gst::PadProbeReturn::Drop
                    }
                }
                _ => gst::PadProbeReturn::Ok,
            },
        );
    }

    let seen = Arc::new(Mutex::new(Seen::default()));
    {
        let seen = Arc::clone(&seen);
        scale
            .static_pad("src")
            .unwrap()
            .add_probe(gst::PadProbeType::BUFFER, move |_, info| {
                if let Some(gst::PadProbeData::Buffer(b)) = &info.data {
                    let wh = frame_size(b).unwrap_or((0, 0));
                    let mut s = seen.lock().unwrap();
                    s.buffers += 1;
                    s.since_step += 1;
                    if s.sizes.last() != Some(&wh) {
                        eprintln!("  image to the encoder -> {}x{}", wh.0, wh.1);
                        s.sizes.push(wh);
                    }
                }
                gst::PadProbeReturn::Ok
            });
    }
    {
        let seen = Arc::clone(&seen);
        sink.static_pad("sink")
            .unwrap()
            .add_probe(gst::PadProbeType::BUFFER, move |_, _| {
                seen.lock().unwrap().encoded += 1;
                gst::PadProbeReturn::Ok
            });
    }

    pipeline
        .set_state(gst::State::Playing)
        .map_err(|e| format!("set Playing: {e:?}"))?;

    let bus = pipeline.bus().unwrap();
    let start = Instant::now();
    let mut step = 0;
    let mut err: Option<String> = None;
    let mut first_frame_at: Option<Instant> = None;
    while start.elapsed() < std::time::Duration::from_secs(30) {
        if let Some(msg) = bus.timed_pop(gst::ClockTime::from_mseconds(100))
            && let gst::MessageView::Error(e) = msg.view()
        {
            err = Some(format!(
                "{}: {} ({:?})",
                e.src().map(|s| s.path_string()).unwrap_or_default(),
                e.error(),
                e.debug()
            ));
            break;
        }
        let (n, since) = {
            let s = seen.lock().unwrap();
            (s.buffers, s.since_step)
        };
        if n > 0 && first_frame_at.is_none() {
            first_frame_at = Some(Instant::now());
        }
        if since >= 60 {
            step += 1;
            if step == steps.len() {
                break;
            }
            let (w, h) = steps[step];
            eprintln!("  input -> {w}x{h} after {n} frames");
            input.set_property("caps", caps((w, h)));
            seen.lock().unwrap().since_step = 0;
        }
    }
    let elapsed = first_frame_at
        .map(|t| t.elapsed().as_secs_f64())
        .unwrap_or(0.0);
    let (sizes, buffers, encoded) = {
        let s = seen.lock().unwrap();
        (s.sizes.clone(), s.buffers, s.encoded)
    };
    let _ = pipeline.set_state(gst::State::Null);
    if let Some(e) = err {
        return Err(format!("{e} (sizes so far: {sizes:?})"));
    }
    if step < steps.len() {
        return Err(format!(
            "stalled at input step {step} after {buffers} frames (sizes: {sizes:?})"
        ));
    }
    let fps = if elapsed > 0.0 {
        (encoded.saturating_sub(1)) as f64 / elapsed
    } else {
        0.0
    };
    Ok((sizes, fps, encoded))
}

fn run_step_for(codec: &str) {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    let Some(enc) = vulkan_element(&format!("{codec}enc"), &node) else {
        skip!("no Vulkan {codec} encoder on {node}");
    };
    // `vulkanh265enc`'s src template advertises main-444, which its profile map cannot
    // open: pin main, as a real encode pipeline does.
    let enc_caps = if codec == "h265" {
        "! video/x-h265,profile=main "
    } else {
        ""
    };
    let (sizes, fps, encoded) = match step_input(&enc, enc_caps, &node, &INPUT_STEPS, false) {
        Ok(v) => v,
        // The encoder could not open a video session on this driver: nothing to do with
        // the scaler (the same pipeline without it fails identically).
        Err(e) if e.contains("Unable to start vulkan encoder") => {
            skip!("{enc}: no usable Vulkan video session on this driver: {e}")
        }
        Err(e) => panic!("{enc}: {e}"),
    };
    eprintln!("{enc}: sizes={sizes:?} encoded={encoded} fps={fps:.1}");
    assert_eq!(
        sizes,
        vec![(1280, 720)],
        "{enc}: every image must reach the encoder at the output size"
    );
    // Not 55+: `cargo test` runs the other GPU tests alongside, and a small iGPU then
    // encodes ~52 fps while the same test alone holds 60.
    assert!(
        fps >= 45.0,
        "{enc}: expected >= 45 fps encoded at 60 fps input, got {fps:.1}"
    );
}

#[test]
#[ignore = "needs a GPU with Vulkan H.264 encode; run via ci/harness.sh gpu"]
fn h264_input_steps_keep_the_output_size() {
    run_step_for("h264");
}

#[test]
#[ignore = "needs a GPU with Vulkan H.265 encode; run via ci/harness.sh gpu"]
fn h265_input_steps_keep_the_output_size() {
    run_step_for("h265");
}

#[test]
#[ignore = "needs a GPU with Vulkan AV1 encode; run via ci/harness.sh gpu"]
fn av1_input_steps_keep_the_output_size() {
    run_step_for("av1");
}

/// Two sequential sessions in one process: a streaming server runs many, so the scaler's
/// per-session engine and the borrowed device must come apart cleanly at stop().
#[test]
#[ignore = "needs a GPU with Vulkan H.264 encode; run via ci/harness.sh gpu"]
fn two_sessions_in_one_process() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    let Some(enc) = vulkan_element("h264enc", &node) else {
        skip!("no Vulkan h264 encoder on {node}");
    };
    for session in 1..=2 {
        let (sizes, _, _) = step_input(&enc, "", &node, &INPUT_STEPS, false)
            .unwrap_or_else(|e| panic!("session {session}: {e}"));
        assert_eq!(sizes, vec![(1280, 720)], "session {session}");
    }
}

/// The producer changes size with no caps event reaching the scaler, starting from the
/// output size. Each image must still reach the encoder at the output size: a smaller one
/// handed on unchecked is an encoder read past its end (an MMU fault on NVIDIA).
#[test]
#[ignore = "needs a GPU with Vulkan H.264 encode; run via ci/harness.sh gpu"]
fn sizes_follow_the_buffers_not_the_caps() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    let Some(enc) = vulkan_element("h264enc", &node) else {
        skip!("no Vulkan h264 encoder on {node}");
    };
    let steps = [(1280, 720), (960, 540), (1920, 1080), (1280, 720)];
    let (sizes, _, _) =
        step_input(&enc, "", &node, &steps, true).unwrap_or_else(|e| panic!("{enc}: {e}"));
    assert_eq!(
        sizes,
        vec![(1280, 720)],
        "{enc}: every image at the output size"
    );
}

#[test]
#[ignore = "needs a GPU with a Vulkan h264 encoder; run via ci/harness.sh gpu"]
fn equal_size_costs_no_gpu_work() {
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    let Some(enc) = vulkan_element("h264enc", &node) else {
        skip!("no Vulkan h264 encoder on {node}");
    };
    let desc = format!(
        "waylanddisplaysrc render-node={node} vulkan=true num-buffers=30 \
         ! video/x-raw(memory:VulkanImage),format=NV12,width=1280,height=720,framerate=60/1 \
         ! vulkanscale name=scale \
         ! capsfilter caps=video/x-raw\\(memory:VulkanImage\\),format=NV12,width=1280,height=720 \
         ! {enc} ! h264parse ! fakesink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .expect("parse")
        .downcast::<gst::Pipeline>()
        .unwrap();
    let scale = pipeline.by_name("scale").unwrap();
    // The first memory of every buffer on each side of the scaler: equal means the producer's
    // image went on as is.
    let mems = |pad: &str| {
        let seen = Arc::new(Mutex::new(Vec::<usize>::new()));
        let s = Arc::clone(&seen);
        scale
            .static_pad(pad)
            .unwrap()
            .add_probe(gst::PadProbeType::BUFFER, move |_, info| {
                if let Some(gst::PadProbeData::Buffer(b)) = &info.data {
                    s.lock().unwrap().push(b.peek_memory(0).as_ptr() as usize);
                }
                gst::PadProbeReturn::Ok
            });
        seen
    };
    let (before, after) = (mems("sink"), mems("src"));
    pipeline.set_state(gst::State::Playing).expect("playing");
    let bus = pipeline.bus().unwrap();
    let mut eos = false;
    for msg in bus.iter_timed(gst::ClockTime::from_seconds(30)) {
        match msg.view() {
            gst::MessageView::Eos(..) => {
                eos = true;
                break;
            }
            gst::MessageView::Error(e) => {
                let _ = pipeline.set_state(gst::State::Null);
                panic!("{}: {:?}", e.error(), e.debug());
            }
            _ => {}
        }
    }
    let _ = pipeline.set_state(gst::State::Null);
    assert!(eos, "pipeline did not reach EOS");
    let (before, after) = (before.lock().unwrap(), after.lock().unwrap());
    assert!(!after.is_empty(), "no buffers left the scaler");
    assert_eq!(
        *before, *after,
        "at equal size the producer's images must reach the encoder unscaled"
    );
}

/// A scaled frame leaves with the PTS, DTS and duration it came in with. `prepare_output_buffer`
/// is overridden, so GstBaseTransform copies no metadata: without the explicit stamp the
/// frames carry no PTS, the RTP timestamps stop advancing and a browser drops the stream's
/// frames as duplicates. The compositor sets no DTS or duration, so a probe on
/// the scaler's sink gives every input frame a known one, and each setter in the element
/// then has to be what carries it across.
#[test]
#[ignore = "needs a GPU with a Vulkan h264 encoder; run via ci/harness.sh gpu"]
fn scaled_buffers_keep_the_input_timestamps() {
    const FRAMES: usize = 30;
    const DURATION: gst::ClockTime = gst::ClockTime::from_nseconds(16_666_667);
    type Stamp = (
        Option<gst::ClockTime>,
        Option<gst::ClockTime>,
        Option<gst::ClockTime>,
    );
    init();
    let Some(node) = render_node_for(&["nvidia", "amdgpu"]) else {
        skip!("no nvidia or amd render node")
    };
    let Some(enc) = vulkan_element("h264enc", &node) else {
        skip!("no Vulkan h264 encoder on {node}")
    };
    let desc = format!(
        "waylanddisplaysrc render-node={node} vulkan=true num-buffers={FRAMES} \
         ! video/x-raw(memory:VulkanImage),format=NV12,width=1920,height=1080,framerate=60/1 \
         ! vulkanscale name=scale \
         ! capsfilter caps=video/x-raw\\(memory:VulkanImage\\),format=NV12,width=1280,height=720 \
         ! {enc} ! h264parse ! fakesink sync=false"
    );
    let pipeline = gst::parse::launch(&desc)
        .expect("parse")
        .downcast::<gst::Pipeline>()
        .unwrap();
    let scale = pipeline.by_name("scale").unwrap();
    let before = Arc::new(Mutex::new(Vec::<Stamp>::new()));
    let after = Arc::new(Mutex::new(Vec::<Stamp>::new()));
    let seen = Arc::clone(&before);
    scale
        .static_pad("sink")
        .unwrap()
        .add_probe(gst::PadProbeType::BUFFER, move |_, info| {
            if let Some(gst::PadProbeData::Buffer(b)) = &mut info.data {
                let b = b.make_mut();
                b.set_dts(b.pts());
                b.set_duration(DURATION);
                seen.lock().unwrap().push((b.pts(), b.dts(), b.duration()));
            }
            gst::PadProbeReturn::Ok
        });
    let seen = Arc::clone(&after);
    scale
        .static_pad("src")
        .unwrap()
        .add_probe(gst::PadProbeType::BUFFER, move |_, info| {
            if let Some(gst::PadProbeData::Buffer(b)) = &info.data {
                seen.lock().unwrap().push((b.pts(), b.dts(), b.duration()));
            }
            gst::PadProbeReturn::Ok
        });
    pipeline.set_state(gst::State::Playing).expect("playing");
    let bus = pipeline.bus().unwrap();
    let mut eos = false;
    for msg in bus.iter_timed(gst::ClockTime::from_seconds(30)) {
        match msg.view() {
            gst::MessageView::Eos(..) => {
                eos = true;
                break;
            }
            gst::MessageView::Error(e) => {
                let _ = pipeline.set_state(gst::State::Null);
                panic!("{}: {:?}", e.error(), e.debug());
            }
            _ => {}
        }
    }
    let _ = pipeline.set_state(gst::State::Null);
    let (before, after) = (before.lock().unwrap(), after.lock().unwrap());
    assert!(eos, "pipeline did not reach EOS");
    assert_eq!(before.len(), FRAMES, "the source must deliver every frame");
    assert_eq!(after.len(), FRAMES, "every frame must leave the scaler");
    assert_eq!(
        *before, *after,
        "the scaled buffers must carry the input's PTS, DTS and duration"
    );
    assert!(
        after
            .iter()
            .all(|(pts, dts, dur)| pts.is_some() && dts.is_some() && *dur == Some(DURATION)),
        "a scaled buffer lost its PTS, DTS or duration: {after:?}"
    );
    assert!(
        after.windows(2).all(|w| w[0].0 < w[1].0),
        "PTS must strictly increase across the scaled frames: {after:?}"
    );
}
