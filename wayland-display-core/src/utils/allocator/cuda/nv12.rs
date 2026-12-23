//! CUDA texture conversion for a single compositor output. The EGL array is
//! owned by CUDAImage. Every consumer gets a reference to the completed
//! NV12 memory, never to the compositor target that will be rendered again.
use super::*;
use gst_video::{VideoFormat, VideoInfo};
use std::ffi::{CString, c_char};

type Handle = *mut c_void;

// Match CUDA_RESOURCE_DESC's 128-byte union and its native pointer alignment.
// Unused entries of CUDA_TEXTURE_DESC (mipmap, border and reserved) stay zero.
#[repr(C)]
union ResourceData {
    array: CUarray,
    reserved: [u32; 32],
}
#[repr(C)]
struct Resource {
    kind: u32,
    data: ResourceData,
    flags: u32,
}
#[repr(C)]
struct Texture {
    address: [u32; 3],
    filter: u32,
    flags: u32,
    reserved: [u32; 21],
}
unsafe extern "C" {
    fn gst_cuda_nvrtc_compile(source: *const c_char) -> *mut c_char;
    fn CuModuleLoadData(module: *mut Handle, data: *const c_void) -> CUresult;
    fn CuModuleUnload(module: Handle) -> CUresult;
    fn CuModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> CUresult;
    fn CuTexObjectCreate(
        texture: *mut u64,
        resource: *const Resource,
        desc: *const Texture,
        view: *const c_void,
    ) -> CUresult;
    fn CuTexObjectDestroy(texture: u64) -> CUresult;
    fn CuLaunchKernel(
        function: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: CUstream,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> CUresult;
    fn CuStreamSynchronize(stream: CUstream) -> CUresult;
}

#[derive(Debug)]
pub(crate) struct Converter {
    context: *mut GstCudaContext,
    module: Handle,
    function: Handle,
    texture: u64,
    pub(crate) output: VideoInfoDmaDrm,
}

impl Drop for Converter {
    fn drop(&mut self) {
        unsafe {
            if gst_cuda_context_push(self.context) != glib_ffi::GFALSE {
                if self.texture != 0 {
                    CuTexObjectDestroy(self.texture);
                }
                if !self.module.is_null() {
                    CuModuleUnload(self.module);
                }
                gst_cuda_context_pop(ptr::null_mut());
            }
            gst_ffi::gst_object_unref(self.context.cast());
        }
    }
}

impl Converter {
    pub(crate) fn new(
        frame: &CUeglFrame,
        ctx: &CUDAContext,
        output: VideoInfoDmaDrm,
    ) -> Result<Self, String> {
        let (width, height) = (output.width(), output.height());
        if frame.frame_type != 0
            || frame.plane_count != 1
            || frame.width != width
            || frame.height != height
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || width == 0
            || height == 0
            || frame.num_channels != 4
            || frame.cu_format != 1
        {
            return Err(format!(
                "Unsupported CUDA array {}x{}, type {}, channels {}, format {}",
                frame.width, frame.height, frame.frame_type, frame.num_channels, frame.cu_format
            ));
        }
        let array = unsafe { frame.frame.p_array[0] };
        if array.is_null() {
            return Err("Missing compositor array".into());
        }
        let mut result = Self {
            context: unsafe { gst_ffi::gst_object_ref(ctx.ptr.cast()).cast() },
            module: ptr::null_mut(),
            function: ptr::null_mut(),
            texture: 0,
            output,
        };
        let source = CString::new(include_str!("nv12.cu")).map_err(|e| e.to_string())?;
        let ptx = unsafe { gst_cuda_nvrtc_compile(source.as_ptr()) };
        if ptx.is_null() {
            return Err("NVRTC compilation failed".into());
        }
        let loaded = cuda_call!(unsafe { CuModuleLoadData(&mut result.module, ptx.cast()) });
        unsafe { glib_ffi::g_free(ptx.cast()) };
        loaded?;
        cuda_call!(unsafe {
            CuModuleGetFunction(&mut result.function, result.module, c"to_nv12".as_ptr())
        })?;
        let mut resource = Resource {
            kind: 0, // CU_RESOURCE_TYPE_ARRAY
            data: ResourceData { reserved: [0; 32] },
            flags: 0,
        };
        resource.data.array = array;
        // Clamp, point filtering, unnormalized coordinates, integer channels.
        let desc = Texture {
            address: [1; 3],
            filter: 0,
            flags: 1,
            reserved: [0; 21],
        };
        cuda_call!(unsafe {
            CuTexObjectCreate(&mut result.texture, &resource, &desc, ptr::null())
        })?;
        Ok(result)
    }

    pub(crate) fn convert(
        &self,
        buffer: &mut gst::Buffer,
        ctx: &CUDAContext,
    ) -> Result<VideoInfo, Box<dyn std::error::Error>> {
        let (mapped, video) = map_output(buffer, ctx)?;
        let map = &mapped.map;
        let (mut width, mut height) = (self.output.width(), self.output.height());
        validate_layout(&video, width, height, map.size)?;
        let stream = ctx.stream().map_or(ptr::null_mut(), |s| unsafe {
            gst_cuda_stream_get_handle(s.stream)
        });
        let mut texture = self.texture;
        let mut y = map.data as u64 + video.offset()[0] as u64;
        let mut uv = map.data as u64 + video.offset()[1] as u64;
        let (mut sy, mut suv) = (video.stride()[0], video.stride()[1]);
        let mut args = [
            (&raw mut texture).cast(),
            (&raw mut y).cast(),
            (&raw mut uv).cast(),
            (&raw mut width).cast(),
            (&raw mut height).cast(),
            (&raw mut sy).cast(),
            (&raw mut suv).cast(),
        ];
        // The GL target can be reused as soon as we return. Complete all texture
        // reads before handing back ownership and publishing the output.
        cuda_call!(unsafe {
            CuLaunchKernel(
                self.function,
                width.div_ceil(32),
                height.div_ceil(16),
                1,
                16,
                8,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        cuda_call!(unsafe { CuStreamSynchronize(stream) })?;
        Ok(video)
    }
}

fn validate_layout(
    info: &VideoInfo,
    width: u32,
    height: u32,
    size: usize,
) -> Result<(), &'static str> {
    if info.format() != VideoFormat::Nv12
        || (info.width(), info.height()) != (width, height)
        || info.stride().iter().any(|&v| v < width as i32)
    {
        return Err("Incompatible NV12 buffer layout");
    }
    for (plane, rows) in [height, height / 2].into_iter().enumerate() {
        let bytes = u64::from(rows) * info.stride()[plane] as u64;
        // The kernel uses signed 32-bit row offsets, with separate plane bases.
        let limit = if plane == 0 {
            info.offset()[1].min(size)
        } else {
            size
        };
        if bytes > i32::MAX as u64 || limit.saturating_sub(info.offset()[plane]) < bytes as usize {
            return Err("CUDA plane outside the mapped buffer");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nv12_layout_checks_padding_offsets_and_plane_bounds() {
        crate::utils::tests::test_init();
        let info = VideoInfo::builder(VideoFormat::Nv12, 2404, 1080)
            .stride(&[2560, 2560])
            .offset(&[0, 2560 * 1080])
            .build()
            .unwrap();
        let size = 2560 * 1620;
        assert!(validate_layout(&info, 2404, 1080, size).is_ok());
        assert!(validate_layout(&info, 2404, 1080, size - 1).is_err());
        assert!(validate_layout(&info, 2404, 1082, size).is_err());
        let overlap = VideoInfo::builder(VideoFormat::Nv12, 2404, 1080)
            .stride(&[2560, 2560])
            .offset(&[0, 2560 * 1079])
            .build()
            .unwrap();
        assert!(validate_layout(&overlap, 2404, 1080, size).is_err());
        let wrong_format = VideoInfo::builder(VideoFormat::Bgra, 2404, 1080)
            .build()
            .unwrap();
        assert!(validate_layout(&wrong_format, 2404, 1080, size).is_err());
    }
}
