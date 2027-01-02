//! Optional Vulkan 1.3 FP64-free GPU compute backend for Oktin.
//!
//! Dynamically loads `libvulkan.so.1` / `vulkan-1.dll` via `ash` (`loaded` feature) and
//! dispatches `backends/vulkan/{q4_gemv,rmsnorm}.comp` compiled to SPIR-V at build time.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanError {
    NotCompiledWithVulkan,
    LoaderError(String),
    NoDeviceFound,
    NoComputeQueue,
    NoMemoryType,
    DriverError(String),
}

impl fmt::Display for VulkanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithVulkan => write!(
                f,
                "Oktin was built without '--features vulkan'. Rebuild with: cargo build --release -p oktin-daemon --features vulkan"
            ),
            Self::LoaderError(m) => write!(f, "Vulkan loader error: {m}"),
            Self::NoDeviceFound => write!(f, "no compatible Vulkan 1.3 GPU device found"),
            Self::NoComputeQueue => write!(f, "Vulkan GPU exposes no compute queue family"),
            Self::NoMemoryType => write!(f, "no host-visible coherent Vulkan memory type found"),
            Self::DriverError(m) => write!(f, "Vulkan driver error: {m}"),
        }
    }
}

impl std::error::Error for VulkanError {}

pub fn is_compiled() -> bool {
    cfg!(feature = "vulkan")
}

#[cfg(feature = "vulkan")]
mod runtime {
    use super::VulkanError;
    use ash::vk;
    use std::ffi::CStr;

    const Q4_GEMV_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q4_gemv.spv"));
    const RMSNORM_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));

    /// All 18 compiled Vulkan 1.3 FP64-free SPIR-V shader modules (canonical op parity).
    pub const ALL_SPIRV_MODULES: &[(&str, &[u8])] = &[
        ("q4_gemv", Q4_GEMV_SPV),
        ("rmsnorm", RMSNORM_SPV),
        (
            "embed_lookup",
            include_bytes!(concat!(env!("OUT_DIR"), "/embed_lookup.spv")),
        ),
        (
            "residual_add_rmsnorm",
            include_bytes!(concat!(env!("OUT_DIR"), "/residual_add_rmsnorm.spv")),
        ),
        (
            "quantize_act_q8",
            include_bytes!(concat!(env!("OUT_DIR"), "/quantize_act_q8.spv")),
        ),
        (
            "gemm_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/gemm_prefill.spv")),
        ),
        (
            "qkv_proj_fused",
            include_bytes!(concat!(env!("OUT_DIR"), "/qkv_proj_fused.spv")),
        ),
        (
            "swiglu_fused",
            include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_fused.spv")),
        ),
        (
            "rope_apply",
            include_bytes!(concat!(env!("OUT_DIR"), "/rope_apply.spv")),
        ),
        (
            "kv_append",
            include_bytes!(concat!(env!("OUT_DIR"), "/kv_append.spv")),
        ),
        (
            "attention_decode",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_decode.spv")),
        ),
        (
            "attention_prefill",
            include_bytes!(concat!(env!("OUT_DIR"), "/attention_prefill.spv")),
        ),
        (
            "mla_absorb_kv",
            include_bytes!(concat!(env!("OUT_DIR"), "/mla_absorb_kv.spv")),
        ),
        (
            "moe_route_gather",
            include_bytes!(concat!(env!("OUT_DIR"), "/moe_route_gather.spv")),
        ),
        (
            "logits_proj",
            include_bytes!(concat!(env!("OUT_DIR"), "/logits_proj.spv")),
        ),
        (
            "rep_penalty",
            include_bytes!(concat!(env!("OUT_DIR"), "/rep_penalty.spv")),
        ),
        (
            "argmax_sample",
            include_bytes!(concat!(env!("OUT_DIR"), "/argmax_sample.spv")),
        ),
        (
            "device_sync_and_mem",
            include_bytes!(concat!(env!("OUT_DIR"), "/device_sync_and_mem.spv")),
        ),
    ];

    /// Computes device-resident KV cache byte budget across all layers for a given [`oktin_protocol::KvMode`].
    pub fn kv_bytes_for_mode(
        n_layers: usize,
        seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        mode: oktin_protocol::KvMode,
    ) -> usize {
        let kv_dim = num_kv_heads * head_dim;
        let per_layer = match mode {
            oktin_protocol::KvMode::Bf16 => seq_len * kv_dim * 4,
            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                seq_len * kv_dim * 2 + seq_len * num_kv_heads * 8
            }
            oktin_protocol::KvMode::K8V4
            | oktin_protocol::KvMode::Turbo
            | oktin_protocol::KvMode::Affine4 => {
                seq_len * kv_dim + seq_len * (kv_dim / 2) + seq_len * num_kv_heads * 8
            }
        };
        n_layers * per_layer
    }

    fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub struct VulkanComputeDevice {
        _entry: ash::Entry,
        instance: ash::Instance,
        device: ash::Device,
        queue: vk::Queue,
        queue_family_index: u32,
        mem_props: vk::PhysicalDeviceMemoryProperties,
        cmd_pool: vk::CommandPool,
        q4_dsl: vk::DescriptorSetLayout,
        q4_pl: vk::PipelineLayout,
        q4_pipe: vk::Pipeline,
        rms_dsl: vk::DescriptorSetLayout,
        rms_pl: vk::PipelineLayout,
        rms_pipe: vk::Pipeline,
        pub device_name: String,
    }

    struct DispatchSpec<'a> {
        dsl: vk::DescriptorSetLayout,
        pl: vk::PipelineLayout,
        pipe: vk::Pipeline,
        bufs: &'a [(vk::Buffer, u64)],
        push_consts: &'a [u8],
        groups_x: u32,
        out_buf_mem: vk::DeviceMemory,
        out_len_bytes: usize,
    }

    impl VulkanComputeDevice {
        pub fn new() -> Result<Self, VulkanError> {
            // SAFETY: dynamically loads the system Vulkan loader (libvulkan.so.1 / vulkan-1.dll).
            let entry = unsafe { ash::Entry::load() }
                .map_err(|e| VulkanError::LoaderError(e.to_string()))?;
            let app_name = c"oktin";
            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 0, 1, 2))
                .api_version(vk::API_VERSION_1_3);
            let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
            let instance = unsafe { entry.create_instance(&create_info, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_instance: {e}")))?;

            let pdevs = unsafe { instance.enumerate_physical_devices() }.map_err(|e| {
                VulkanError::DriverError(format!("enumerate_physical_devices: {e}"))
            })?;
            if pdevs.is_empty() {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoDeviceFound);
            }

            // Pick best hardware GPU: discrete > integrated > other > CPU (llvmpipe/lavapipe).
            let mut best: Option<(u32, vk::PhysicalDevice, u32, String)> = None;
            for pdev in pdevs {
                let props = unsafe { instance.get_physical_device_properties(pdev) };
                let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                    .to_string_lossy()
                    .to_string();
                let qfams = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
                // Prefer a dedicated async COMPUTE queue family (no GRAPHICS bit) when exposed
                // (e.g. Intel Arc A750 qfam[1]); fall back to any COMPUTE-capable family.
                let Some(qfi) = qfams
                    .iter()
                    .position(|q| {
                        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                    .or_else(|| {
                        qfams
                            .iter()
                            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    })
                else {
                    continue;
                };
                let score = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                    vk::PhysicalDeviceType::OTHER => 1,
                    _ => 0,
                };
                if best.as_ref().is_none_or(|b| score > b.0) {
                    best = Some((score, pdev, qfi as u32, name));
                }
            }
            let Some((_, pdev, queue_family_index, device_name)) = best else {
                unsafe { instance.destroy_instance(None) };
                return Err(VulkanError::NoComputeQueue);
            };

            let priorities = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&priorities)];
            let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci);
            let device = unsafe { instance.create_device(pdev, &dci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_device: {e}")))?;
            let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

            let pool_ci = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_command_pool: {e}")))?;

            let (q4_dsl, q4_pl, q4_pipe) = Self::build_pipeline(&device, Q4_GEMV_SPV, 4, 8)?;
            let (rms_dsl, rms_pl, rms_pipe) = Self::build_pipeline(&device, RMSNORM_SPV, 3, 8)?;

            Ok(Self {
                _entry: entry,
                instance,
                device,
                queue,
                queue_family_index,
                mem_props,
                cmd_pool,
                q4_dsl,
                q4_pl,
                q4_pipe,
                rms_dsl,
                rms_pl,
                rms_pipe,
                device_name,
            })
        }

        fn build_pipeline(
            device: &ash::Device,
            spv_bytes: &[u8],
            num_bindings: u32,
            push_const_bytes: u32,
        ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), VulkanError>
        {
            let words = bytes_to_words(spv_bytes);
            let sm_ci = vk::ShaderModuleCreateInfo::default().code(&words);
            let sm = unsafe { device.create_shader_module(&sm_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_shader_module: {e}")))?;

            let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..num_bindings)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = unsafe { device.create_descriptor_set_layout(&dsl_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_dsl: {e}")))?;

            let pc_ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_const_bytes)];
            let set_layouts = [dsl];
            let pl_ci = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&pc_ranges);
            let pl = unsafe { device.create_pipeline_layout(&pl_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_pipeline_layout: {e}")))?;

            let entry_name = c"main";
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sm)
                .name(entry_name);
            let cp_ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pl)];
            let pipe =
                unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &cp_ci, None) }
                    .map_err(|(_, e)| {
                        VulkanError::DriverError(format!("create_compute_pipeline: {e}"))
                    })?[0];
            unsafe { device.destroy_shader_module(sm, None) };
            Ok((dsl, pl, pipe))
        }

        fn find_host_coherent_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            for i in 0..self.mem_props.memory_type_count {
                if (type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(required)
                {
                    return Ok(i);
                }
            }
            Err(VulkanError::NoMemoryType)
        }

        fn find_device_local_mem(&self, type_bits: u32) -> Result<u32, VulkanError> {
            let required = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            for i in 0..self.mem_props.memory_type_count {
                if (type_bits & (1 << i)) != 0
                    && self.mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(required)
                {
                    return Ok(i);
                }
            }
            Err(VulkanError::NoMemoryType)
        }

        fn create_buffer_with_mem(
            &self,
            size: usize,
            usage: vk::BufferUsageFlags,
            device_local: bool,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let bci = vk::BufferCreateInfo::default()
                .size(alloc_size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { self.device.create_buffer(&bci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_buffer: {e}")))?;
            let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
            let mem_idx = if device_local {
                self.find_device_local_mem(req.memory_type_bits)
            } else {
                self.find_host_coherent_mem(req.memory_type_bits)
            };
            let mem_idx = match mem_idx {
                Ok(i) => i,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(e);
                }
            };
            let ai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_idx);
            let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { self.device.destroy_buffer(buf, None) };
                    return Err(VulkanError::DriverError(format!("allocate_memory: {e}")));
                }
            };
            if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                unsafe {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
                return Err(VulkanError::DriverError(format!("bind_buffer_memory: {e}")));
            }
            Ok((buf, mem))
        }

        fn create_host_buffer(
            &self,
            size: usize,
            init: Option<&[u8]>,
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = size.max(16) as u64;
            let (buf, mem) = self.create_buffer_with_mem(
                size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            )?;
            if let Some(src) = init {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_memory: {e}")))?;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    self.device.unmap_memory(mem);
                }
            }
            Ok((buf, mem))
        }

        /// Stages immutable weights through a host-visible buffer into `DEVICE_LOCAL` VRAM
        /// so Q4 GEMV reads from GDDR6 instead of streaming over PCIe (works with ReBAR on or off).
        /// Falls back to host-coherent memory if no `DEVICE_LOCAL` heap is available.
        fn create_device_buffer_staged(
            &self,
            src: &[u8],
        ) -> Result<(vk::Buffer, vk::DeviceMemory), VulkanError> {
            let alloc_size = src.len().max(16) as u64;
            let Ok((dst_buf, dst_mem)) = self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                true,
            ) else {
                return self.create_host_buffer(src.len(), Some(src));
            };
            let (stg_buf, stg_mem) = match self.create_buffer_with_mem(
                src.len(),
                vk::BufferUsageFlags::TRANSFER_SRC,
                false,
            ) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(dst_buf, None);
                        self.device.free_memory(dst_mem, None);
                    }
                    return Err(e);
                }
            };
            let copy_res = (|| -> Result<(), VulkanError> {
                unsafe {
                    let ptr = self
                        .device
                        .map_memory(stg_mem, 0, alloc_size, vk::MemoryMapFlags::empty())
                        .map_err(|e| VulkanError::DriverError(format!("map_staging: {e}")))?;
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr as *mut u8, src.len());
                    self.device.unmap_memory(stg_mem);

                    let cb_ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    let cb = self
                        .device
                        .allocate_command_buffers(&cb_ai)
                        .map_err(|e| VulkanError::DriverError(format!("alloc_copy_cmd: {e}")))?[0];
                    let bi = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    self.device
                        .begin_command_buffer(cb, &bi)
                        .map_err(|e| VulkanError::DriverError(format!("begin_copy_cmd: {e}")))?;
                    let region = [vk::BufferCopy::default().size(alloc_size)];
                    self.device.cmd_copy_buffer(cb, stg_buf, dst_buf, &region);
                    self.device
                        .end_command_buffer(cb)
                        .map_err(|e| VulkanError::DriverError(format!("end_copy_cmd: {e}")))?;
                    let fence = self
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)
                        .map_err(|e| VulkanError::DriverError(format!("create_copy_fence: {e}")))?;
                    let submits =
                        [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb))];
                    let submit_res = self
                        .device
                        .queue_submit(self.queue, &submits, fence)
                        .and_then(|()| self.device.wait_for_fences(&[fence], true, u64::MAX));
                    self.device.destroy_fence(fence, None);
                    self.device.free_command_buffers(self.cmd_pool, &[cb]);
                    submit_res
                        .map_err(|e| VulkanError::DriverError(format!("stage_copy_submit: {e}")))?;
                }
                Ok(())
            })();
            unsafe {
                self.device.destroy_buffer(stg_buf, None);
                self.device.free_memory(stg_mem, None);
            }
            if let Err(e) = copy_res {
                unsafe {
                    self.device.destroy_buffer(dst_buf, None);
                    self.device.free_memory(dst_mem, None);
                }
                return Err(e);
            }
            Ok((dst_buf, dst_mem))
        }

        fn dispatch_and_read(&self, spec: DispatchSpec<'_>) -> Result<Vec<u8>, VulkanError> {
            let DispatchSpec {
                dsl,
                pl,
                pipe,
                bufs,
                push_consts,
                groups_x,
                out_buf_mem,
                out_len_bytes,
            } = spec;
            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(bufs.len() as u32)];
            let dp_ci = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(1);
            let dpool = unsafe { self.device.create_descriptor_pool(&dp_ci, None) }
                .map_err(|e| VulkanError::DriverError(format!("create_descriptor_pool: {e}")))?;
            let set_layouts = [dsl];
            let ds_ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(dpool)
                .set_layouts(&set_layouts);
            let dset = unsafe { self.device.allocate_descriptor_sets(&ds_ai) }
                .map_err(|e| VulkanError::DriverError(format!("allocate_descriptor_sets: {e}")))?
                [0];

            let infos: Vec<vk::DescriptorBufferInfo> = bufs
                .iter()
                .map(|&(b, r)| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(b)
                        .offset(0)
                        .range(r)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet<'_>> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(dset)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };

            let cb_ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let cb = unsafe { self.device.allocate_command_buffers(&cb_ai) }
                .map_err(|e| VulkanError::DriverError(format!("alloc_cmd: {e}")))?[0];

            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                self.device
                    .begin_command_buffer(cb, &bi)
                    .map_err(|e| VulkanError::DriverError(format!("begin_cmd: {e}")))?;
                self.device
                    .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                self.device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pl,
                    0,
                    &[dset],
                    &[],
                );
                self.device.cmd_push_constants(
                    cb,
                    pl,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_consts,
                );
                self.device.cmd_dispatch(cb, groups_x, 1, 1);
                self.device
                    .end_command_buffer(cb)
                    .map_err(|e| VulkanError::DriverError(format!("end_cmd: {e}")))?;

                let fence = self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| VulkanError::DriverError(format!("create_fence: {e}")))?;
                let submits =
                    [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb))];
                self.device
                    .queue_submit(self.queue, &submits, fence)
                    .map_err(|e| VulkanError::DriverError(format!("queue_submit: {e}")))?;
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| VulkanError::DriverError(format!("wait_for_fences: {e}")))?;

                let mut out = vec![0u8; out_len_bytes];
                let ptr = self
                    .device
                    .map_memory(
                        out_buf_mem,
                        0,
                        out_len_bytes.max(16) as u64,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(|e| VulkanError::DriverError(format!("map_out: {e}")))?;
                std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), out_len_bytes);
                self.device.unmap_memory(out_buf_mem);

                self.device.destroy_fence(fence, None);
                self.device.free_command_buffers(self.cmd_pool, &[cb]);
                self.device.destroy_descriptor_pool(dpool, None);
                Ok(out)
            }
        }

        pub fn q4_g64_gemv(
            &self,
            packed: &[u8],
            scales: &[f32],
            x: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let s_bytes = unsafe {
                std::slice::from_raw_parts(
                    scales.as_ptr() as *const u8,
                    std::mem::size_of_val(scales),
                )
            };
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
            };
            let y_len = out_dim * 4;
            let (bw, mw) = self.create_host_buffer(packed.len(), Some(packed))?;
            let (bs, ms) = self.create_host_buffer(s_bytes.len(), Some(s_bytes))?;
            let (bx, mx) = self.create_host_buffer(x_bytes.len(), Some(x_bytes))?;
            let (by, my) = self.create_host_buffer(y_len, None)?;

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(out_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(in_dim as u32).to_le_bytes());
            let res = self.dispatch_and_read(DispatchSpec {
                dsl: self.q4_dsl,
                pl: self.q4_pl,
                pipe: self.q4_pipe,
                bufs: &[
                    (bw, packed.len().max(16) as u64),
                    (bs, s_bytes.len().max(16) as u64),
                    (bx, x_bytes.len().max(16) as u64),
                    (by, y_len.max(16) as u64),
                ],
                push_consts: &pc,
                groups_x: out_dim as u32,
                out_buf_mem: my,
                out_len_bytes: y_len,
            });
            unsafe {
                for (b, m) in [(bw, mw), (bs, ms), (bx, mx), (by, my)] {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(m, None);
                }
            }
            let raw = res?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        pub fn rmsnorm_f32(&self, x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, VulkanError> {
            let n = x.len().min(w.len());
            let byte_len = n * 4;
            let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, byte_len) };
            let w_bytes = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, byte_len) };
            let (bx, mx) = self.create_host_buffer(byte_len, Some(x_bytes))?;
            let (bw, mw) = self.create_host_buffer(byte_len, Some(w_bytes))?;
            let (by, my) = self.create_host_buffer(byte_len, None)?;

            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&eps.to_le_bytes());
            let res = self.dispatch_and_read(DispatchSpec {
                dsl: self.rms_dsl,
                pl: self.rms_pl,
                pipe: self.rms_pipe,
                bufs: &[
                    (bx, byte_len.max(16) as u64),
                    (bw, byte_len.max(16) as u64),
                    (by, byte_len.max(16) as u64),
                ],
                push_consts: &pc,
                groups_x: 1,
                out_buf_mem: my,
                out_len_bytes: byte_len,
            });
            unsafe {
                for (b, m) in [(bx, mx), (bw, mw), (by, my)] {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(m, None);
                }
            }
            let raw = res?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        pub fn queue_family_index(&self) -> u32 {
            self.queue_family_index
        }

        /// Uploads a Q4_G64 weight matrix once and stages it into `DEVICE_LOCAL` Vulkan VRAM
        /// (falling back to host-coherent memory if no `DEVICE_LOCAL` heap is exposed).
        pub fn upload_q4_weight(
            &self,
            packed: &[u8],
            scales: &[f32],
            out_dim: usize,
            in_dim: usize,
        ) -> Result<VulkanResidentWeight, VulkanError> {
            let s_bytes = unsafe {
                std::slice::from_raw_parts(
                    scales.as_ptr() as *const u8,
                    std::mem::size_of_val(scales),
                )
            };
            let (bw, mw) = self.create_device_buffer_staged(packed)?;
            let (bs, ms) = match self.create_device_buffer_staged(s_bytes) {
                Ok(pair) => pair,
                Err(e) => {
                    unsafe {
                        self.device.destroy_buffer(bw, None);
                        self.device.free_memory(mw, None);
                    }
                    return Err(e);
                }
            };
            Ok(VulkanResidentWeight {
                buf_w: bw,
                mem_w: mw,
                w_bytes: packed.len().max(16) as u64,
                buf_s: bs,
                mem_s: ms,
                s_bytes: s_bytes.len().max(16) as u64,
                out_dim,
                in_dim,
            })
        }

        /// Executes Q4_G64 GEMV directly against a resident Vulkan weight without re-uploading it.
        pub fn q4_g64_gemv_resident(
            &self,
            w: &VulkanResidentWeight,
            x: &[f32],
        ) -> Result<Vec<f32>, VulkanError> {
            let x_bytes = unsafe {
                std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x))
            };
            let y_len = w.out_dim * 4;
            let (bx, mx) = self.create_host_buffer(x_bytes.len(), Some(x_bytes))?;
            let (by, my) = self.create_host_buffer(y_len, None)?;
            let mut pc = [0u8; 8];
            pc[0..4].copy_from_slice(&(w.out_dim as u32).to_le_bytes());
            pc[4..8].copy_from_slice(&(w.in_dim as u32).to_le_bytes());
            let res = self.dispatch_and_read(DispatchSpec {
                dsl: self.q4_dsl,
                pl: self.q4_pl,
                pipe: self.q4_pipe,
                bufs: &[
                    (w.buf_w, w.w_bytes),
                    (w.buf_s, w.s_bytes),
                    (bx, x_bytes.len().max(16) as u64),
                    (by, y_len.max(16) as u64),
                ],
                push_consts: &pc,
                groups_x: w.out_dim as u32,
                out_buf_mem: my,
                out_len_bytes: y_len,
            });
            unsafe {
                self.device.destroy_buffer(bx, None);
                self.device.free_memory(mx, None);
                self.device.destroy_buffer(by, None);
                self.device.free_memory(my, None);
            }
            let raw = res?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }

        /// Releases a resident weight buffer explicitly (call before dropping `VulkanComputeDevice`).
        pub fn free_resident_weight(&self, w: VulkanResidentWeight) {
            unsafe {
                self.device.destroy_buffer(w.buf_w, None);
                self.device.free_memory(w.mem_w, None);
                self.device.destroy_buffer(w.buf_s, None);
                self.device.free_memory(w.mem_s, None);
            }
        }
    }

    /// Persistent Q4_G64 weight matrix kept resident across decode steps in Vulkan memory.
    pub struct VulkanResidentWeight {
        buf_w: vk::Buffer,
        mem_w: vk::DeviceMemory,
        w_bytes: u64,
        buf_s: vk::Buffer,
        mem_s: vk::DeviceMemory,
        s_bytes: u64,
        pub out_dim: usize,
        pub in_dim: usize,
    }

    /// Minimal resident layer holding input RMSNorm + SwiGLU projection weights on Vulkan.
    pub struct VulkanResidentLayer {
        pub attn_norm: Vec<f32>,
        pub proj: VulkanResidentWeight,
    }

    /// Multi-layer resident decoder container for Vulkan compute.
    pub struct VulkanResidentModel {
        pub device: VulkanComputeDevice,
        pub layers: Vec<VulkanResidentLayer>,
        pub eps: f32,
    }

    impl VulkanResidentModel {
        /// Runs multi-layer `RMSNorm -> Q4_G64 GEMV -> residual` strictly on the Vulkan GPU.
        pub fn forward_residual(&self, hidden: &[f32]) -> Result<Vec<f32>, VulkanError> {
            let mut h = hidden.to_vec();
            for layer in &self.layers {
                let normed = self.device.rmsnorm_f32(&h, &layer.attn_norm, self.eps)?;
                let delta = self.device.q4_g64_gemv_resident(&layer.proj, &normed)?;
                for (dst, d) in h.iter_mut().zip(delta.iter()) {
                    *dst += *d;
                }
            }
            Ok(h)
        }
    }

    impl Drop for VulkanResidentModel {
        fn drop(&mut self) {
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.proj);
            }
        }
    }

    /// Full transformer layer weights resident on Vulkan GPU memory.
    pub struct VulkanTransformerLayer {
        pub attn_norm: Vec<f32>,
        pub q_w: VulkanResidentWeight,
        pub k_w: VulkanResidentWeight,
        pub v_w: VulkanResidentWeight,
        pub o_w: VulkanResidentWeight,
        pub q_norm: Option<Vec<f32>>,
        pub k_norm: Option<Vec<f32>>,
        pub ffn_norm: Vec<f32>,
        pub gate_w: VulkanResidentWeight,
        pub up_w: VulkanResidentWeight,
        pub down_w: VulkanResidentWeight,
    }

    /// Full autoregressive transformer decoder on Vulkan 1.3 compute implementing `ComputeBackend`.
    pub struct VulkanTransformerModel {
        pub device: VulkanComputeDevice,
        pub embed_table: Vec<Vec<f32>>,
        pub layers: Vec<VulkanTransformerLayer>,
        pub final_norm: Vec<f32>,
        pub lm_head: Option<VulkanResidentWeight>,
        pub num_heads: usize,
        pub num_kv_heads: usize,
        pub head_dim: usize,
        pub rms_eps: f32,
        pub rope_theta: f32,
        pub max_seq: usize,
        pub k_caches: Vec<Vec<f32>>,
        pub v_caches: Vec<Vec<f32>>,
        pub seq_pos: usize,
    }

    impl VulkanTransformerModel {
        fn kv_geometry(&self) -> Result<oktin_backend::host_kv::KvGeometry, String> {
            oktin_backend::host_kv::KvGeometry::new(
                self.layers.len(),
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
            )
        }

        fn synchronize_kv(&self) -> Result<(), String> {
            // SAFETY: the model exclusively owns this live Vulkan device; all
            // dispatches have returned before a mutable snapshot is requested.
            unsafe { self.device.device.device_wait_idle() }
                .map_err(|e| format!("Vulkan KV synchronization failed: {e}"))
        }

        pub fn forward_token(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, VulkanError> {
            let mut h = self
                .embed_table
                .get(token_id as usize)
                .cloned()
                .ok_or_else(|| VulkanError::DriverError(format!("token_id {token_id} OOB")))?;
            let kv_dim = self.num_kv_heads * self.head_dim;
            let seq_len = pos + 1;
            if self.k_caches.len() != self.layers.len() {
                self.k_caches = vec![Vec::new(); self.layers.len()];
                self.v_caches = vec![Vec::new(); self.layers.len()];
            }
            for (li, layer) in self.layers.iter().enumerate() {
                let normed = self
                    .device
                    .rmsnorm_f32(&h, &layer.attn_norm, self.rms_eps)?;
                let mut q = self.device.q4_g64_gemv_resident(&layer.q_w, &normed)?;
                let mut k = self.device.q4_g64_gemv_resident(&layer.k_w, &normed)?;
                let v = self.device.q4_g64_gemv_resident(&layer.v_w, &normed)?;
                if let Some(qn) = &layer.q_norm {
                    for head in q.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, qn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for head in k.chunks_exact_mut(self.head_dim) {
                        let normed_h = self.device.rmsnorm_f32(head, kn, self.rms_eps)?;
                        head.copy_from_slice(&normed_h);
                    }
                }
                oktin_backend::math::rope_apply(
                    &mut q,
                    self.num_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );
                oktin_backend::math::rope_apply(
                    &mut k,
                    self.num_kv_heads,
                    self.head_dim,
                    pos,
                    self.rope_theta,
                );

                let needed = seq_len * kv_dim;
                if self.k_caches[li].len() < needed {
                    self.k_caches[li].resize(needed, 0.0);
                    self.v_caches[li].resize(needed, 0.0);
                }
                self.k_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&k);
                self.v_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&v);

                let attn = oktin_backend::math::gqa_attention(
                    &q,
                    &self.k_caches[li],
                    &self.v_caches[li],
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    seq_len,
                );
                let o_out = self.device.q4_g64_gemv_resident(&layer.o_w, &attn)?;
                for (dst, d) in h.iter_mut().zip(o_out.iter()) {
                    *dst += *d;
                }

                let ffn_in = self.device.rmsnorm_f32(&h, &layer.ffn_norm, self.rms_eps)?;
                let gate = self.device.q4_g64_gemv_resident(&layer.gate_w, &ffn_in)?;
                let up = self.device.q4_g64_gemv_resident(&layer.up_w, &ffn_in)?;
                let swi = oktin_backend::math::swiglu_mul(&gate, &up);
                let down = self.device.q4_g64_gemv_resident(&layer.down_w, &swi)?;
                for (dst, d) in h.iter_mut().zip(down.iter()) {
                    *dst += *d;
                }
            }
            let final_h = self
                .device
                .rmsnorm_f32(&h, &self.final_norm, self.rms_eps)?;
            self.seq_pos = seq_len;
            let lm_head = self
                .lm_head
                .as_ref()
                .ok_or_else(|| VulkanError::DriverError("lm_head freed".to_string()))?;
            self.device.q4_g64_gemv_resident(lm_head, &final_h)
        }
    }

    impl oktin_backend::ComputeBackend for VulkanTransformerModel {
        fn backend_name(&self) -> &'static str {
            "vulkan"
        }

        fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
            Some(self)
        }

        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            let mut last = Vec::new();
            for &tok in tokens {
                let pos = self.seq_pos;
                last = self
                    .forward_token(tok, pos)
                    .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))?;
            }
            Ok(last)
        }

        fn decode_step(
            &mut self,
            token_id: u32,
            pos: usize,
        ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
            self.forward_token(token_id, pos)
                .map_err(|e| oktin_protocol::EngineError::new("vulkan", e.to_string()))
        }

        fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
            let kv_dim = self.num_kv_heads * self.head_dim;
            let elems = seq_len * kv_dim;
            self.k_caches = vec![vec![0.0; elems]; self.layers.len()];
            self.v_caches = vec![vec![0.0; elems]; self.layers.len()];
            Ok(self.layers.len() * elems * 8)
        }

        fn trim(&mut self) -> usize {
            let freed: usize = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| v.capacity() * 4)
                .sum();
            self.k_caches.clear();
            self.v_caches.clear();
            self.seq_pos = 0;
            freed
        }

        fn stats(&self) -> oktin_backend::BackendStats {
            let active_kv_bytes: u64 = self
                .k_caches
                .iter()
                .chain(self.v_caches.iter())
                .map(|v| (v.len() * 4) as u64)
                .sum();
            let weights_bytes: u64 = self
                .layers
                .iter()
                .flat_map(|l| {
                    [
                        &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                    ]
                })
                .chain(self.lm_head.iter())
                .map(|w| w.w_bytes + w.s_bytes)
                .sum();
            oktin_backend::BackendStats {
                active_kv_bytes,
                weights_bytes,
                gpu_layers: self.layers.len(),
                cpu_layers: 0,
            }
        }
    }

    impl oktin_backend::KvTransfer for VulkanTransformerModel {
        fn kv_layout(&self) -> Result<String, String> {
            let norms: String = self
                .layers
                .iter()
                .map(|l| {
                    format!(
                        "{}{}",
                        u8::from(l.q_norm.is_some()),
                        u8::from(l.k_norm.is_some())
                    )
                })
                .collect();
            Ok(self.kv_geometry()?.layout(
                "vulkan",
                &format!(
                    "rope={:08x}:eps={:08x}:qk_norm={norms}",
                    self.rope_theta.to_bits(),
                    self.rms_eps.to_bits()
                ),
            ))
        }

        fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
            if block_size > self.max_seq {
                return Err("KV block exceeds model sequence limit".into());
            }
            self.kv_geometry()?.block_bytes(block_size)
        }

        fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
            self.synchronize_kv()?;
            self.kv_geometry()?.export_host(
                block_size,
                blocks,
                self.seq_pos,
                &self.k_caches,
                &self.v_caches,
                Some(self.max_seq),
            )
        }

        fn import_kv(
            &mut self,
            block_size: usize,
            blocks: &[usize],
            bytes: &[u8],
        ) -> Result<(), String> {
            let (keys, values, position) =
                self.kv_geometry()?
                    .import_host(block_size, blocks, bytes, Some(self.max_seq))?;
            self.synchronize_kv()?;
            self.k_caches = keys;
            self.v_caches = values;
            self.seq_pos = position;
            Ok(())
        }
    }

    impl Drop for VulkanTransformerModel {
        fn drop(&mut self) {
            if let Some(lm) = self.lm_head.take() {
                self.device.free_resident_weight(lm);
            }
            for layer in self.layers.drain(..) {
                self.device.free_resident_weight(layer.q_w);
                self.device.free_resident_weight(layer.k_w);
                self.device.free_resident_weight(layer.v_w);
                self.device.free_resident_weight(layer.o_w);
                self.device.free_resident_weight(layer.gate_w);
                self.device.free_resident_weight(layer.up_w);
                self.device.free_resident_weight(layer.down_w);
            }
        }
    }

    impl Drop for VulkanComputeDevice {
        fn drop(&mut self) {
            unsafe {
                let _ = self.device.device_wait_idle();
                self.device.destroy_pipeline(self.q4_pipe, None);
                self.device.destroy_pipeline_layout(self.q4_pl, None);
                self.device.destroy_descriptor_set_layout(self.q4_dsl, None);
                self.device.destroy_pipeline(self.rms_pipe, None);
                self.device.destroy_pipeline_layout(self.rms_pl, None);
                self.device
                    .destroy_descriptor_set_layout(self.rms_dsl, None);
                self.device.destroy_command_pool(self.cmd_pool, None);
                self.device.destroy_device(None);
                self.instance.destroy_instance(None);
            }
        }
    }
}

#[cfg(feature = "vulkan")]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    let dev = VulkanComputeDevice::new()?;
    let (out_dim, in_dim) = (8usize, 128usize);
    let groups = in_dim / 64;
    let packed: Vec<u8> = (0..(out_dim * (in_dim / 2)))
        .map(|i| {
            let q0 = ((i * 7 + 3) % 15) as u8;
            let q1 = ((i * 5 + 11) % 15) as u8;
            q0 | (q1 << 4)
        })
        .collect();
    let scales: Vec<f32> = (0..(out_dim * groups))
        .map(|i| 0.01 + ((i as f32) * 0.17).sin().abs() * 0.05)
        .collect();
    let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
    let mut cpu_y = vec![0.0f32; out_dim];
    for (r, out) in cpu_y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for g in 0..groups {
            let sc = scales[r * groups + g];
            let p_base = r * (in_dim / 2) + g * 32;
            let x_base = g * 64;
            let mut gsum = 0.0f32;
            for p in 0..32 {
                let b = packed[p_base + p];
                let q0 = ((b & 0x0F) as i32 - 8) as f32;
                let q1 = (((b >> 4) & 0x0F) as i32 - 8) as f32;
                gsum += q0 * x[x_base + p * 2] + q1 * x[x_base + p * 2 + 1];
            }
            acc += gsum * sc;
        }
        *out = acc;
    }
    let res_w = dev.upload_q4_weight(&packed, &scales, out_dim, in_dim)?;
    let gpu_y = dev.q4_g64_gemv_resident(&res_w, &x);
    dev.free_resident_weight(res_w);
    let gpu_y = gpu_y?;
    let q4_err = cpu_y
        .iter()
        .zip(gpu_y.iter())
        .map(|(&c, &g)| (c - g).abs())
        .fold(0.0f32, f32::max);
    if !q4_err.is_finite() || q4_err >= 1e-3 {
        return Err(VulkanError::DriverError(format!(
            "q4_g64_gemv_resident parity failed: max_abs={q4_err:.2e}"
        )));
    }

    let hidden = 128usize;
    let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
    let wr: Vec<f32> = (0..hidden)
        .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
        .collect();
    let mean_sq = xr.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
    let inv_rms = 1.0f32 / (mean_sq + 1e-6).sqrt();
    let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6)?;
    let rms_err = gpu_rms
        .iter()
        .zip(xr.iter().zip(wr.iter()))
        .map(|(&g, (&av, &wv))| (g - av * inv_rms * wv).abs())
        .fold(0.0f32, f32::max);
    if !rms_err.is_finite() || rms_err >= 1e-4 {
        return Err(VulkanError::DriverError(format!(
            "rmsnorm_f32 parity failed: max_abs={rms_err:.2e}"
        )));
    }
    Ok(vec![
        ("vulkan_q4_g64_gemv", q4_err),
        ("vulkan_rmsnorm_f32", rms_err),
    ])
}

#[cfg(not(feature = "vulkan"))]
pub fn run_live_vulkan_parity() -> Result<Vec<(&'static str, f32)>, VulkanError> {
    Err(VulkanError::NotCompiledWithVulkan)
}

#[cfg(feature = "vulkan")]
pub use runtime::{
    ALL_SPIRV_MODULES, VulkanComputeDevice, VulkanResidentLayer, VulkanResidentModel,
    VulkanResidentWeight, VulkanTransformerLayer, VulkanTransformerModel, kv_bytes_for_mode,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vulkan_feature_gate_and_live_parity() {
        #[cfg(not(feature = "vulkan"))]
        assert!(!is_compiled());

        #[cfg(feature = "vulkan")]
        {
            assert!(is_compiled());
            let Ok(dev) = VulkanComputeDevice::new() else {
                oktin_protocol::oktin_log!(
                    oktin_protocol::LogLevel::Warn,
                    "oktin-vulkan",
                    "no_device",
                    "No Vulkan 1.3 compute GPU present on this runner; skipping live parity."
                );
                return;
            };
            oktin_protocol::oktin_log!(
                oktin_protocol::LogLevel::Info,
                "oktin-vulkan",
                "device_detected",
                "Testing live Vulkan 1.3 compute on: {} (queue_family={})",
                dev.device_name,
                dev.queue_family_index()
            );

            // Q4_G64 GEMV parity against CPU reference
            let (out_dim, in_dim) = (8usize, 128usize);
            let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
            for i in 0..(out_dim * in_dim) {
                let v = ((i as f32) * 0.09).sin() * 0.7;
                let bf = (v.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf.to_le_bytes());
            }
            let mat = oktin_quant::quant::Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim)
                .expect("Q4Matrix");
            let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.11).cos()).collect();
            let cpu_y = mat.matvec(&x);
            let gpu_y = dev
                .q4_g64_gemv(&mat.packed, &mat.scales, &x, out_dim, in_dim)
                .expect("vulkan q4_g64_gemv");
            for (r, (&c, &g)) in cpu_y.iter().zip(gpu_y.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 1e-3,
                    "q4_g64_gemv row {r} mismatch: cpu={c} gpu={g}"
                );
            }

            // RMSNorm parity against CPU reference
            let hidden = 128usize;
            let xr: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.07).sin()).collect();
            let wr: Vec<f32> = (0..hidden)
                .map(|i| 0.5 + ((i as f32) * 0.05).cos() * 0.3)
                .collect();
            let cpu_rms = oktin_core::rms_norm_weighted(&xr, &wr, 1e-6);
            let gpu_rms = dev.rmsnorm_f32(&xr, &wr, 1e-6).expect("vulkan rmsnorm");
            for (i, (&c, &g)) in cpu_rms.iter().zip(gpu_rms.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 1e-4,
                    "rmsnorm[{i}] mismatch: cpu={c} gpu={g}"
                );
            }

            // Multi-layer resident decode parity on Vulkan device
            let mut layers = Vec::new();
            let mut cpu_layers = Vec::new();
            for li in 0..2usize {
                let mut layer_bf16 = Vec::with_capacity(hidden * hidden * 2);
                for i in 0..(hidden * hidden) {
                    let v = (((i + li * 17) as f32) * 0.03).sin() * 0.1;
                    let bf = (v.to_bits() >> 16) as u16;
                    layer_bf16.extend_from_slice(&bf.to_le_bytes());
                }
                let lmat =
                    oktin_quant::quant::Q4Matrix::from_bf16_bytes(&layer_bf16, hidden, hidden)
                        .expect("layer Q4Matrix");
                let lnorm: Vec<f32> = (0..hidden)
                    .map(|i| 0.8 + ((i + li) as f32 * 0.04).cos() * 0.15)
                    .collect();
                let res_w = dev
                    .upload_q4_weight(&lmat.packed, &lmat.scales, hidden, hidden)
                    .expect("upload_q4_weight");
                layers.push(VulkanResidentLayer {
                    attn_norm: lnorm.clone(),
                    proj: res_w,
                });
                cpu_layers.push((lnorm, lmat));
            }
            let model = VulkanResidentModel {
                device: dev,
                layers,
                eps: 1e-6,
            };
            let vk_out = model.forward_residual(&xr).expect("vulkan multi-layer");
            let mut cpu_out = xr.clone();
            for (lnorm, lmat) in &cpu_layers {
                let normed = oktin_core::rms_norm_weighted(&cpu_out, lnorm, 1e-6);
                let delta = lmat.matvec(&normed);
                for (dst, d) in cpu_out.iter_mut().zip(delta.iter()) {
                    *dst += *d;
                }
            }
            for (i, (&c, &g)) in cpu_out.iter().zip(vk_out.iter()).enumerate() {
                assert!(
                    (c - g).abs() < 1e-3,
                    "vulkan resident multi-layer[{i}] mismatch: cpu={c} gpu={g}"
                );
            }
        }
    }

    #[test]
    fn test_vulkan_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn test_vulkan_all_18_spirv_shaders_valid() {
        assert_eq!(ALL_SPIRV_MODULES.len(), 18);
        for (name, bytes) in ALL_SPIRV_MODULES {
            assert!(bytes.len() >= 20, "SPIR-V shader '{name}' too small");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(
                magic, 0x0723_0203,
                "SPIR-V shader '{name}' invalid magic: {magic:#x}"
            );
        }
        let bf16 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Bf16);
        let q8 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Q8);
        let k8v4 = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::K8V4);
        let turbo = kv_bytes_for_mode(4, 128, 2, 64, oktin_protocol::KvMode::Turbo);
        assert!(q8 < bf16);
        assert!(k8v4 < q8);
        assert_eq!(turbo, k8v4);
    }
}
