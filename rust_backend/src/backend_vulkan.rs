//! Raw C-ABI Vulkan 1.2/1.3 compute backend (ZERO external crates, ZERO SDK).
//! Loads `vulkan-1.dll` / `libvulkan.so.1` dynamically at runtime and executes
//! pure-Rust SPIR-V 1.3 quantized GEMV shaders asynchronously via `VkFence`.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::Mutex;

use crate::os::DynLib;
use crate::quant::GgmlType;
use crate::spirv::emit_gemv_spirv;

type VkResult = i32;
type VkHandle = u64;
type VkDispatch = *mut core::ffi::c_void;

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub device_type: u32, // 2=discrete, 1=integrated
    pub vendor_id: u32,
    pub api_version: u32,
    pub total_vram: u64,
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    p_application_name: *const core::ffi::c_char,
    application_version: u32,
    p_engine_name: *const core::ffi::c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const core::ffi::c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const core::ffi::c_char,
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const core::ffi::c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const core::ffi::c_char,
    p_enabled_features: *const core::ffi::c_void,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    granularity: [u32; 3],
}

#[repr(C)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
    _pad: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    allocation_size: u64,
    memory_type_index: u32,
    _pad: u32,
}

#[repr(C)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const VkHandle,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const VkHandle,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    stage: u32,
    module: VkHandle,
    p_name: *const core::ffi::c_char,
    p_specialization_info: *const core::ffi::c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkHandle,
    base_pipeline_handle: VkHandle,
    base_pipeline_index: i32,
    _pad: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    dtype: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    descriptor_pool: VkHandle,
    descriptor_set_count: u32,
    p_set_layouts: *const VkHandle,
}

#[repr(C)]
struct VkDescriptorBufferInfo {
    buffer: VkHandle,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    dst_set: VkHandle,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const core::ffi::c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const VkHandle,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    command_pool: VkHandle,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
    p_inheritance_info: *const core::ffi::c_void,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkHandle,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const VkDispatch,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const VkHandle,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const core::ffi::c_void,
    flags: u32,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: u64,
    dst_offset: u64,
    size: u64,
}

type FnCreateInstance = unsafe extern "system" fn(*const VkInstanceCreateInfo, *const core::ffi::c_void, *mut VkDispatch) -> VkResult;
type FnDestroyInstance = unsafe extern "system" fn(VkDispatch, *const core::ffi::c_void);
type FnEnumPhys = unsafe extern "system" fn(VkDispatch, *mut u32, *mut VkDispatch) -> VkResult;
type FnGetPhysProps = unsafe extern "system" fn(VkDispatch, *mut u8);
type FnGetPhysMem = unsafe extern "system" fn(VkDispatch, *mut VkPhysicalDeviceMemoryProperties);
type FnGetQFamily = unsafe extern "system" fn(VkDispatch, *mut u32, *mut VkQueueFamilyProperties);
type FnCreateDevice = unsafe extern "system" fn(VkDispatch, *const VkDeviceCreateInfo, *const core::ffi::c_void, *mut VkDispatch) -> VkResult;
type FnDestroyDevice = unsafe extern "system" fn(VkDispatch, *const core::ffi::c_void);
type FnGetDeviceQueue = unsafe extern "system" fn(VkDispatch, u32, u32, *mut VkDispatch);
type FnCreateBuffer = unsafe extern "system" fn(VkDispatch, *const VkBufferCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyBuffer = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnGetBufMemReq = unsafe extern "system" fn(VkDispatch, VkHandle, *mut VkMemoryRequirements);
type FnAllocMem = unsafe extern "system" fn(VkDispatch, *const VkMemoryAllocateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnFreeMem = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnBindBufMem = unsafe extern "system" fn(VkDispatch, VkHandle, VkHandle, u64) -> VkResult;
type FnMapMem = unsafe extern "system" fn(VkDispatch, VkHandle, u64, u64, u32, *mut *mut core::ffi::c_void) -> VkResult;
type FnUnmapMem = unsafe extern "system" fn(VkDispatch, VkHandle);
type FnCreateDsl = unsafe extern "system" fn(VkDispatch, *const VkDescriptorSetLayoutCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyDsl = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnCreatePl = unsafe extern "system" fn(VkDispatch, *const VkPipelineLayoutCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyPl = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnCreateSm = unsafe extern "system" fn(VkDispatch, *const VkShaderModuleCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroySm = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnCreateCp = unsafe extern "system" fn(VkDispatch, VkHandle, u32, *const VkComputePipelineCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyPipe = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnCreateDp = unsafe extern "system" fn(VkDispatch, *const VkDescriptorPoolCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyDp = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnAllocDs = unsafe extern "system" fn(VkDispatch, *const VkDescriptorSetAllocateInfo, *mut VkHandle) -> VkResult;
type FnUpdateDs = unsafe extern "system" fn(VkDispatch, u32, *const VkWriteDescriptorSet, u32, *const core::ffi::c_void);
type FnCreateCmdPool = unsafe extern "system" fn(VkDispatch, *const VkCommandPoolCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyCmdPool = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnAllocCmdBuf = unsafe extern "system" fn(VkDispatch, *const VkCommandBufferAllocateInfo, *mut VkDispatch) -> VkResult;
type FnBeginCmdBuf = unsafe extern "system" fn(VkDispatch, *const VkCommandBufferBeginInfo) -> VkResult;
type FnEndCmdBuf = unsafe extern "system" fn(VkDispatch) -> VkResult;
type FnResetCmdBuf = unsafe extern "system" fn(VkDispatch, u32) -> VkResult;
type FnCmdBindPipe = unsafe extern "system" fn(VkDispatch, u32, VkHandle);
type FnCmdBindDs = unsafe extern "system" fn(VkDispatch, u32, VkHandle, u32, u32, *const VkHandle, u32, *const u32);
type FnCmdPush = unsafe extern "system" fn(VkDispatch, VkHandle, u32, u32, u32, *const core::ffi::c_void);
type FnCmdDispatch = unsafe extern "system" fn(VkDispatch, u32, u32, u32);
type FnCmdCopyBuf = unsafe extern "system" fn(VkDispatch, VkHandle, VkHandle, u32, *const VkBufferCopy);
type FnQueueSubmit = unsafe extern "system" fn(VkDispatch, u32, *const VkSubmitInfo, VkHandle) -> VkResult;
type FnCreateFence = unsafe extern "system" fn(VkDispatch, *const VkFenceCreateInfo, *const core::ffi::c_void, *mut VkHandle) -> VkResult;
type FnDestroyFence = unsafe extern "system" fn(VkDispatch, VkHandle, *const core::ffi::c_void);
type FnWaitFences = unsafe extern "system" fn(VkDispatch, u32, *const VkHandle, u32, u64) -> VkResult;
type FnResetFences = unsafe extern "system" fn(VkDispatch, u32, *const VkHandle) -> VkResult;

struct VkApi {
    _lib: DynLib,
    create_instance: FnCreateInstance,
    destroy_instance: FnDestroyInstance,
    enum_phys: FnEnumPhys,
    get_phys_props: FnGetPhysProps,
    get_phys_mem: FnGetPhysMem,
    get_q_family: FnGetQFamily,
    create_device: FnCreateDevice,
    destroy_device: FnDestroyDevice,
    get_device_queue: FnGetDeviceQueue,
    create_buffer: FnCreateBuffer,
    destroy_buffer: FnDestroyBuffer,
    get_buf_mem_req: FnGetBufMemReq,
    alloc_mem: FnAllocMem,
    free_mem: FnFreeMem,
    bind_buf_mem: FnBindBufMem,
    map_mem: FnMapMem,
    unmap_mem: FnUnmapMem,
    create_dsl: FnCreateDsl,
    destroy_dsl: FnDestroyDsl,
    create_pl: FnCreatePl,
    destroy_pl: FnDestroyPl,
    create_sm: FnCreateSm,
    destroy_sm: FnDestroySm,
    create_cp: FnCreateCp,
    destroy_pipe: FnDestroyPipe,
    create_dp: FnCreateDp,
    destroy_dp: FnDestroyDp,
    alloc_ds: FnAllocDs,
    update_ds: FnUpdateDs,
    create_cmd_pool: FnCreateCmdPool,
    destroy_cmd_pool: FnDestroyCmdPool,
    alloc_cmd_buf: FnAllocCmdBuf,
    begin_cmd_buf: FnBeginCmdBuf,
    end_cmd_buf: FnEndCmdBuf,
    reset_cmd_buf: FnResetCmdBuf,
    cmd_bind_pipe: FnCmdBindPipe,
    cmd_bind_ds: FnCmdBindDs,
    cmd_push: FnCmdPush,
    cmd_dispatch: FnCmdDispatch,
    cmd_copy_buf: FnCmdCopyBuf,
    queue_submit: FnQueueSubmit,
    create_fence: FnCreateFence,
    destroy_fence: FnDestroyFence,
    wait_fences: FnWaitFences,
    reset_fences: FnResetFences,
}

fn load_vk_api() -> Result<VkApi, String> {
    #[cfg(windows)]
    let names = ["vulkan-1.dll"];
    #[cfg(target_os = "macos")]
    let names = ["libvulkan.1.dylib", "libMoltenVK.dylib"];
    #[cfg(all(unix, not(target_os = "macos")))]
    let names = ["libvulkan.so.1", "libvulkan.so"];

    let mut last = "Vulkan loader not found".to_string();
    for nm in names {
        match DynLib::open(nm) {
            Ok(lib) => unsafe {
                return Ok(VkApi {
                    create_instance: std::mem::transmute(lib.raw_sym("vkCreateInstance")?),
                    destroy_instance: std::mem::transmute(lib.raw_sym("vkDestroyInstance")?),
                    enum_phys: std::mem::transmute(lib.raw_sym("vkEnumeratePhysicalDevices")?),
                    get_phys_props: std::mem::transmute(lib.raw_sym("vkGetPhysicalDeviceProperties")?),
                    get_phys_mem: std::mem::transmute(lib.raw_sym("vkGetPhysicalDeviceMemoryProperties")?),
                    get_q_family: std::mem::transmute(lib.raw_sym("vkGetPhysicalDeviceQueueFamilyProperties")?),
                    create_device: std::mem::transmute(lib.raw_sym("vkCreateDevice")?),
                    destroy_device: std::mem::transmute(lib.raw_sym("vkDestroyDevice")?),
                    get_device_queue: std::mem::transmute(lib.raw_sym("vkGetDeviceQueue")?),
                    create_buffer: std::mem::transmute(lib.raw_sym("vkCreateBuffer")?),
                    destroy_buffer: std::mem::transmute(lib.raw_sym("vkDestroyBuffer")?),
                    get_buf_mem_req: std::mem::transmute(lib.raw_sym("vkGetBufferMemoryRequirements")?),
                    alloc_mem: std::mem::transmute(lib.raw_sym("vkAllocateMemory")?),
                    free_mem: std::mem::transmute(lib.raw_sym("vkFreeMemory")?),
                    bind_buf_mem: std::mem::transmute(lib.raw_sym("vkBindBufferMemory")?),
                    map_mem: std::mem::transmute(lib.raw_sym("vkMapMemory")?),
                    unmap_mem: std::mem::transmute(lib.raw_sym("vkUnmapMemory")?),
                    create_dsl: std::mem::transmute(lib.raw_sym("vkCreateDescriptorSetLayout")?),
                    destroy_dsl: std::mem::transmute(lib.raw_sym("vkDestroyDescriptorSetLayout")?),
                    create_pl: std::mem::transmute(lib.raw_sym("vkCreatePipelineLayout")?),
                    destroy_pl: std::mem::transmute(lib.raw_sym("vkDestroyPipelineLayout")?),
                    create_sm: std::mem::transmute(lib.raw_sym("vkCreateShaderModule")?),
                    destroy_sm: std::mem::transmute(lib.raw_sym("vkDestroyShaderModule")?),
                    create_cp: std::mem::transmute(lib.raw_sym("vkCreateComputePipelines")?),
                    destroy_pipe: std::mem::transmute(lib.raw_sym("vkDestroyPipeline")?),
                    create_dp: std::mem::transmute(lib.raw_sym("vkCreateDescriptorPool")?),
                    destroy_dp: std::mem::transmute(lib.raw_sym("vkDestroyDescriptorPool")?),
                    alloc_ds: std::mem::transmute(lib.raw_sym("vkAllocateDescriptorSets")?),
                    update_ds: std::mem::transmute(lib.raw_sym("vkUpdateDescriptorSets")?),
                    create_cmd_pool: std::mem::transmute(lib.raw_sym("vkCreateCommandPool")?),
                    destroy_cmd_pool: std::mem::transmute(lib.raw_sym("vkDestroyCommandPool")?),
                    alloc_cmd_buf: std::mem::transmute(lib.raw_sym("vkAllocateCommandBuffers")?),
                    begin_cmd_buf: std::mem::transmute(lib.raw_sym("vkBeginCommandBuffer")?),
                    end_cmd_buf: std::mem::transmute(lib.raw_sym("vkEndCommandBuffer")?),
                    reset_cmd_buf: std::mem::transmute(lib.raw_sym("vkResetCommandBuffer")?),
                    cmd_bind_pipe: std::mem::transmute(lib.raw_sym("vkCmdBindPipeline")?),
                    cmd_bind_ds: std::mem::transmute(lib.raw_sym("vkCmdBindDescriptorSets")?),
                    cmd_push: std::mem::transmute(lib.raw_sym("vkCmdPushConstants")?),
                    cmd_dispatch: std::mem::transmute(lib.raw_sym("vkCmdDispatch")?),
                    cmd_copy_buf: std::mem::transmute(lib.raw_sym("vkCmdCopyBuffer")?),
                    queue_submit: std::mem::transmute(lib.raw_sym("vkQueueSubmit")?),
                    create_fence: std::mem::transmute(lib.raw_sym("vkCreateFence")?),
                    destroy_fence: std::mem::transmute(lib.raw_sym("vkDestroyFence")?),
                    wait_fences: std::mem::transmute(lib.raw_sym("vkWaitForFences")?),
                    reset_fences: std::mem::transmute(lib.raw_sym("vkResetFences")?),
                    _lib: lib,
                });
            },
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn create_vk_instance(api: &VkApi) -> Result<VkDispatch, String> {
    let app_name = CString::new("ferrum").unwrap();
    let app = VkApplicationInfo {
        s_type: 0,
        p_next: std::ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: (1 << 22) | (2 << 12), // Vulkan 1.2 (SPIR-V 1.3 core)
    };
    let ci = VkInstanceCreateInfo {
        s_type: 1,
        p_next: std::ptr::null(),
        flags: 0,
        p_application_info: &app,
        enabled_layer_count: 0,
        pp_enabled_layer_names: std::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: std::ptr::null(),
    };
    let mut inst: VkDispatch = std::ptr::null_mut();
    let rc = unsafe { (api.create_instance)(&ci, std::ptr::null(), &mut inst) };
    if rc != 0 {
        return Err(format!("vkCreateInstance failed: {}", rc));
    }
    Ok(inst)
}

fn phys_info(api: &VkApi, pd: VkDispatch, idx: usize) -> VulkanDeviceInfo {
    let mut raw = [0u8; 1024];
    unsafe { (api.get_phys_props)(pd, raw.as_mut_ptr()) };
    let api_version = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let vendor_id = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let device_type = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
    let name = unsafe { CStr::from_ptr(raw[20..276].as_ptr() as *const core::ffi::c_char) }
        .to_string_lossy()
        .trim()
        .to_string();
    let mut mem: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
    unsafe { (api.get_phys_mem)(pd, &mut mem) };
    let mut total_vram = 0u64;
    for i in 0..(mem.memory_heap_count as usize).min(16) {
        if (mem.memory_heaps[i].flags & 1) != 0 {
            total_vram += mem.memory_heaps[i].size;
        }
    }
    VulkanDeviceInfo { index: idx, name, device_type, vendor_id, api_version, total_vram }
}

pub fn enumerate_vulkan_devices() -> Vec<VulkanDeviceInfo> {
    let api = match load_vk_api() {
        Ok(a) => a,
        Err(_) => return Vec::new(),
    };
    let inst = match create_vk_instance(&api) {
        Ok(i) => i,
        Err(_) => return Vec::new(),
    };
    let mut n = 0u32;
    let _ = unsafe { (api.enum_phys)(inst, &mut n, std::ptr::null_mut()) };
    if n == 0 {
        unsafe { (api.destroy_instance)(inst, std::ptr::null()) };
        return Vec::new();
    }
    let mut pds = vec![std::ptr::null_mut(); n as usize];
    let rc = unsafe { (api.enum_phys)(inst, &mut n, pds.as_mut_ptr()) };
    let out = if rc == 0 {
        pds.iter().enumerate().map(|(i, &pd)| phys_info(&api, pd, i)).collect()
    } else {
        Vec::new()
    };
    unsafe { (api.destroy_instance)(inst, std::ptr::null()) };
    out
}

pub struct VulkanBuffer {
    buf: VkHandle,
    mem: VkHandle,
    pub len: usize,
    mapped: *mut u8,
}

unsafe impl Send for VulkanBuffer {}
unsafe impl Sync for VulkanBuffer {}

pub struct VulkanBackend {
    api: VkApi,
    instance: VkDispatch,
    device: VkDispatch,
    queue: VkDispatch,
    mem_props: VkPhysicalDeviceMemoryProperties,
    dsl: VkHandle,
    pl: VkHandle,
    dp: VkHandle,
    ds: VkHandle,
    cmd_pool: VkHandle,
    cmd_buf: VkDispatch,
    fence: VkHandle,
    pipelines: HashMap<GgmlType, VkHandle>,
    x_buf: VulkanBuffer,
    y_buf: VulkanBuffer,
    max_x: usize,
    max_y: usize,
    io_lock: Mutex<()>,
    pub info: VulkanDeviceInfo,
}

unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    pub fn new(device_idx: Option<usize>) -> Result<Self, String> {
        let api = load_vk_api()?;
        let instance = create_vk_instance(&api)?;
        let mut n = 0u32;
        unsafe { (api.enum_phys)(instance, &mut n, std::ptr::null_mut()) };
        if n == 0 {
            unsafe { (api.destroy_instance)(instance, std::ptr::null()) };
            return Err("no Vulkan devices found".to_string());
        }
        let mut pds = vec![std::ptr::null_mut(); n as usize];
        if unsafe { (api.enum_phys)(instance, &mut n, pds.as_mut_ptr()) } != 0 {
            unsafe { (api.destroy_instance)(instance, std::ptr::null()) };
            return Err("vkEnumeratePhysicalDevices failed".to_string());
        }
        let infos: Vec<VulkanDeviceInfo> = pds.iter().enumerate().map(|(i, &pd)| phys_info(&api, pd, i)).collect();
        let chosen = if let Some(idx) = device_idx {
            if idx >= pds.len() {
                unsafe { (api.destroy_instance)(instance, std::ptr::null()) };
                return Err(format!("Vulkan device {} out of range ({} found)", idx, pds.len()));
            }
            idx
        } else {
            // Prefer discrete GPU (device_type == 2) with highest VRAM.
            infos
                .iter()
                .max_by_key(|d| (if d.device_type == 2 { 2u64 } else if d.device_type == 1 { 1 } else { 0 }, d.total_vram))
                .map(|d| d.index)
                .unwrap_or(0)
        };
        let pd = pds[chosen];
        let info = infos[chosen].clone();

        let mut qn = 0u32;
        unsafe { (api.get_q_family)(pd, &mut qn, std::ptr::null_mut()) };
        let mut qfs: Vec<VkQueueFamilyProperties> = (0..qn).map(|_| unsafe { std::mem::zeroed() }).collect();
        unsafe { (api.get_q_family)(pd, &mut qn, qfs.as_mut_ptr()) };
        let qfam = qfs
            .iter()
            .position(|q| (q.queue_flags & 2) != 0) // VK_QUEUE_COMPUTE_BIT
            .ok_or_else(|| "no Vulkan compute queue family".to_string())? as u32;

        let prio = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: 2, p_next: std::ptr::null(), flags: 0,
            queue_family_index: qfam, queue_count: 1, p_queue_priorities: &prio,
        };
        let dci = VkDeviceCreateInfo {
            s_type: 3, p_next: std::ptr::null(), flags: 0,
            queue_create_info_count: 1, p_queue_create_infos: &qci,
            enabled_layer_count: 0, pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0, pp_enabled_extension_names: std::ptr::null(),
            p_enabled_features: std::ptr::null(),
        };
        let mut device: VkDispatch = std::ptr::null_mut();
        let rc = unsafe { (api.create_device)(pd, &dci, std::ptr::null(), &mut device) };
        if rc != 0 {
            unsafe { (api.destroy_instance)(instance, std::ptr::null()) };
            return Err(format!("vkCreateDevice failed: {}", rc));
        }
        let mut queue: VkDispatch = std::ptr::null_mut();
        unsafe { (api.get_device_queue)(device, qfam, 0, &mut queue) };
        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { (api.get_phys_mem)(pd, &mut mem_props) };

        // Descriptor set layout: binding 0=W, 1=X, 2=Y (StorageBuffer)
        let bindings = [0u32, 1, 2].map(|b| VkDescriptorSetLayoutBinding {
            binding: b, descriptor_type: 7, descriptor_count: 1, stage_flags: 0x20,
            p_immutable_samplers: std::ptr::null(),
        });
        let dsl_ci = VkDescriptorSetLayoutCreateInfo {
            s_type: 32, p_next: std::ptr::null(), flags: 0,
            binding_count: 3, p_bindings: bindings.as_ptr(),
        };
        let mut dsl: VkHandle = 0;
        if unsafe { (api.create_dsl)(device, &dsl_ci, std::ptr::null(), &mut dsl) } != 0 {
            return Err("vkCreateDescriptorSetLayout failed".to_string());
        }
        let pcr = VkPushConstantRange { stage_flags: 0x20, offset: 0, size: 16 };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: 30, p_next: std::ptr::null(), flags: 0,
            set_layout_count: 1, p_set_layouts: &dsl,
            push_constant_range_count: 1, p_push_constant_ranges: &pcr,
        };
        let mut pl: VkHandle = 0;
        if unsafe { (api.create_pl)(device, &pl_ci, std::ptr::null(), &mut pl) } != 0 {
            return Err("vkCreatePipelineLayout failed".to_string());
        }
        let pool_sz = VkDescriptorPoolSize { dtype: 7, descriptor_count: 3 };
        let dp_ci = VkDescriptorPoolCreateInfo {
            s_type: 33, p_next: std::ptr::null(), flags: 0,
            max_sets: 1, pool_size_count: 1, p_pool_sizes: &pool_sz,
        };
        let mut dp: VkHandle = 0;
        if unsafe { (api.create_dp)(device, &dp_ci, std::ptr::null(), &mut dp) } != 0 {
            return Err("vkCreateDescriptorPool failed".to_string());
        }
        let ds_ai = VkDescriptorSetAllocateInfo {
            s_type: 34, p_next: std::ptr::null(), descriptor_pool: dp,
            descriptor_set_count: 1, p_set_layouts: &dsl,
        };
        let mut ds: VkHandle = 0;
        if unsafe { (api.alloc_ds)(device, &ds_ai, &mut ds) } != 0 {
            return Err("vkAllocateDescriptorSets failed".to_string());
        }
        let cp_ci = VkCommandPoolCreateInfo {
            s_type: 39, p_next: std::ptr::null(), flags: 2 /* RESET_COMMAND_BUFFER */,
            queue_family_index: qfam,
        };
        let mut cmd_pool: VkHandle = 0;
        if unsafe { (api.create_cmd_pool)(device, &cp_ci, std::ptr::null(), &mut cmd_pool) } != 0 {
            return Err("vkCreateCommandPool failed".to_string());
        }
        let cb_ai = VkCommandBufferAllocateInfo {
            s_type: 40, p_next: std::ptr::null(), command_pool: cmd_pool,
            level: 0, command_buffer_count: 1,
        };
        let mut cmd_buf: VkDispatch = std::ptr::null_mut();
        if unsafe { (api.alloc_cmd_buf)(device, &cb_ai, &mut cmd_buf) } != 0 {
            return Err("vkAllocateCommandBuffers failed".to_string());
        }
        let f_ci = VkFenceCreateInfo { s_type: 8, p_next: std::ptr::null(), flags: 0 };
        let mut fence: VkHandle = 0;
        if unsafe { (api.create_fence)(device, &f_ci, std::ptr::null(), &mut fence) } != 0 {
            return Err("vkCreateFence failed".to_string());
        }

        // Compile all pure-Rust SPIR-V 1.3 compute pipelines
        let entry = CString::new("main").unwrap();
        let mut pipelines = HashMap::new();
        for qt in [
            GgmlType::F32, GgmlType::F16, GgmlType::BF16,
            GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4_1,
            GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K,
            GgmlType::IQ4NL, GgmlType::IQ4XS,
        ] {
            let code = emit_gemv_spirv(qt);
            let sm_ci = VkShaderModuleCreateInfo {
                s_type: 16, p_next: std::ptr::null(), flags: 0,
                code_size: code.len() * 4, p_code: code.as_ptr(),
            };
            let mut sm: VkHandle = 0;
            let rc = unsafe { (api.create_sm)(device, &sm_ci, std::ptr::null(), &mut sm) };
            if rc != 0 {
                return Err(format!("vkCreateShaderModule({:?}) failed: {}", qt, rc));
            }
            let pipe_ci = VkComputePipelineCreateInfo {
                s_type: 29, p_next: std::ptr::null(), flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: 18, p_next: std::ptr::null(), flags: 0,
                    stage: 0x20, module: sm, p_name: entry.as_ptr(),
                    p_specialization_info: std::ptr::null(),
                },
                layout: pl, base_pipeline_handle: 0, base_pipeline_index: -1, _pad: 0,
            };
            let mut pipe: VkHandle = 0;
            let prc = unsafe { (api.create_cp)(device, 0, 1, &pipe_ci, std::ptr::null(), &mut pipe) };
            unsafe { (api.destroy_sm)(device, sm, std::ptr::null()) };
            if prc != 0 {
                return Err(format!("vkCreateComputePipelines({:?}) failed: {}", qt, prc));
            }
            pipelines.insert(qt, pipe);
        }

        let max_x = 65536usize;
        let max_y = 262144usize;
        let x_buf = alloc_buffer(&api, device, &mem_props, max_x * 4, 0x80 /* STORAGE */, 0x06 /* HOST_VISIBLE|COHERENT */)?;
        let y_buf = alloc_buffer(&api, device, &mem_props, max_y * 4, 0x80 /* STORAGE */, 0x06 /* HOST_VISIBLE|COHERENT */)?;
        if x_buf.mapped.is_null() || y_buf.mapped.is_null() {
            return Err("Vulkan scratch buffer map failed".to_string());
        }

        Ok(Self {
            api, instance, device, queue, mem_props, dsl, pl, dp, ds, cmd_pool, cmd_buf, fence,
            pipelines, x_buf, y_buf, max_x, max_y, io_lock: Mutex::new(()), info,
        })
    }

    pub fn upload_buffer(&self, bytes: &[u8]) -> Result<VulkanBuffer, String> {
        let len = bytes.len().max(16);
        let aligned = (len + 3) & !3;
        let staging = alloc_buffer(&self.api, self.device, &self.mem_props, aligned, 0x01 /* TRANSFER_SRC */, 0x06)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.mapped, bytes.len());
        }
        let dev = alloc_buffer(
            &self.api, self.device, &self.mem_props, aligned,
            0x80 | 0x02 /* STORAGE | TRANSFER_DST */, 0x01 /* DEVICE_LOCAL */,
        );
        let dev_buf = match dev {
            Ok(b) => b,
            Err(_) => {
                // Fallback to host-visible coherent storage buffer (integrated GPU)
                destroy_buffer(&self.api, self.device, staging);
                let hv = alloc_buffer(&self.api, self.device, &self.mem_props, aligned, 0x80, 0x06)?;
                if hv.mapped.is_null() {
                    destroy_buffer(&self.api, self.device, hv);
                    return Err("Vulkan host-visible fallback map failed".to_string());
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), hv.mapped, bytes.len());
                }
                return Ok(hv);
            }
        };
        let _guard = self.io_lock.lock().unwrap();
        let res = unsafe {
            let bi = VkCommandBufferBeginInfo { s_type: 42, p_next: std::ptr::null(), flags: 1, p_inheritance_info: std::ptr::null() };
            let _ = (self.api.reset_cmd_buf)(self.cmd_buf, 0);
            let _ = (self.api.begin_cmd_buf)(self.cmd_buf, &bi);
            let region = VkBufferCopy { src_offset: 0, dst_offset: 0, size: aligned as u64 };
            (self.api.cmd_copy_buf)(self.cmd_buf, staging.buf, dev_buf.buf, 1, &region);
            let _ = (self.api.end_cmd_buf)(self.cmd_buf);
            let _ = (self.api.reset_fences)(self.device, 1, &self.fence);
            let si = VkSubmitInfo {
                s_type: 4, p_next: std::ptr::null(),
                wait_semaphore_count: 0, p_wait_semaphores: std::ptr::null(), p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1, p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0, p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.api.queue_submit)(self.queue, 1, &si, self.fence);
            if rc != 0 {
                Err(format!("vkQueueSubmit copy failed: {}", rc))
            } else if (self.api.wait_fences)(self.device, 1, &self.fence, 1, u64::MAX) != 0 {
                Err("vkWaitForFences copy failed".to_string())
            } else {
                Ok(())
            }
        };
        destroy_buffer(&self.api, self.device, staging);
        res?;
        Ok(dev_buf)
    }

    pub fn free_buffer(&self, buf: VulkanBuffer) {
        destroy_buffer(&self.api, self.device, buf);
    }

    pub fn submit_gemv_async(
        &self,
        qtype: GgmlType,
        w_buf: &VulkanBuffer,
        cols: usize,
        row_off: usize,
        row_count: usize,
        x: &[f32],
    ) -> Result<(), String> {
        if row_count == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || row_count > self.max_y {
            return Err("Vulkan GEMV exceeds scratch buffer".to_string());
        }
        let pipe = *self.pipelines.get(&qtype).ok_or_else(|| format!("missing vk pipeline {:?}", qtype))?;
        let _guard = self.io_lock.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.mapped, x.len() * 4);
            let bi0 = VkDescriptorBufferInfo { buffer: w_buf.buf, offset: 0, range: w_buf.len as u64 };
            let bi1 = VkDescriptorBufferInfo { buffer: self.x_buf.buf, offset: 0, range: (x.len() * 4) as u64 };
            let bi2 = VkDescriptorBufferInfo { buffer: self.y_buf.buf, offset: 0, range: (row_count * 4) as u64 };
            let writes = [
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 0,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi0, p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 1,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi1, p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 2,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi2, p_texel_buffer_view: std::ptr::null(),
                },
            ];
            (self.api.update_ds)(self.device, 3, writes.as_ptr(), 0, std::ptr::null());
            let _ = (self.api.reset_cmd_buf)(self.cmd_buf, 0);
            let bci = VkCommandBufferBeginInfo { s_type: 42, p_next: std::ptr::null(), flags: 1, p_inheritance_info: std::ptr::null() };
            let _ = (self.api.begin_cmd_buf)(self.cmd_buf, &bci);
            (self.api.cmd_bind_pipe)(self.cmd_buf, 1 /* COMPUTE */, pipe);
            (self.api.cmd_bind_ds)(self.cmd_buf, 1, self.pl, 0, 1, &self.ds, 0, std::ptr::null());
            let pc: [u32; 4] = [cols as u32, row_off as u32, row_count as u32, 0];
            (self.api.cmd_push)(self.cmd_buf, self.pl, 0x20, 0, 16, pc.as_ptr() as *const core::ffi::c_void);
            (self.api.cmd_dispatch)(self.cmd_buf, row_count as u32, 1, 1);
            let _ = (self.api.end_cmd_buf)(self.cmd_buf);
            let _ = (self.api.reset_fences)(self.device, 1, &self.fence);
            let si = VkSubmitInfo {
                s_type: 4, p_next: std::ptr::null(),
                wait_semaphore_count: 0, p_wait_semaphores: std::ptr::null(), p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1, p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0, p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.api.queue_submit)(self.queue, 1, &si, self.fence);
            if rc != 0 {
                return Err(format!("vkQueueSubmit compute failed: {}", rc));
            }
        }
        Ok(())
    }

    /// Submit multiple row ranges against one weight buffer in a single Vulkan command buffer
    /// + single `VkFence` (used for concurrent MoE top-k expert dispatch).
    pub fn submit_gemv_batch_async(
        &self,
        qtype: GgmlType,
        w_buf: &VulkanBuffer,
        cols: usize,
        batches: &[(usize, usize)],
        x: &[f32],
    ) -> Result<(), String> {
        let total_rows: usize = batches.iter().map(|&(_, rc)| rc).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if x.len() > self.max_x || total_rows > self.max_y {
            return Err("Vulkan batch GEMV exceeds scratch buffer".to_string());
        }
        let pipe = *self.pipelines.get(&qtype).ok_or_else(|| format!("missing vk pipeline {:?}", qtype))?;
        let _guard = self.io_lock.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, self.x_buf.mapped, x.len() * 4);
            let bi0 = VkDescriptorBufferInfo { buffer: w_buf.buf, offset: 0, range: w_buf.len as u64 };
            let bi1 = VkDescriptorBufferInfo { buffer: self.x_buf.buf, offset: 0, range: (x.len() * 4) as u64 };
            let bi2 = VkDescriptorBufferInfo { buffer: self.y_buf.buf, offset: 0, range: (total_rows * 4) as u64 };
            let writes = [
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 0,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi0, p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 1,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi1, p_texel_buffer_view: std::ptr::null(),
                },
                VkWriteDescriptorSet {
                    s_type: 35, p_next: std::ptr::null(), dst_set: self.ds, dst_binding: 2,
                    dst_array_element: 0, descriptor_count: 1, descriptor_type: 7,
                    p_image_info: std::ptr::null(), p_buffer_info: &bi2, p_texel_buffer_view: std::ptr::null(),
                },
            ];
            (self.api.update_ds)(self.device, 3, writes.as_ptr(), 0, std::ptr::null());
            let _ = (self.api.reset_cmd_buf)(self.cmd_buf, 0);
            let bci = VkCommandBufferBeginInfo { s_type: 42, p_next: std::ptr::null(), flags: 1, p_inheritance_info: std::ptr::null() };
            let _ = (self.api.begin_cmd_buf)(self.cmd_buf, &bci);
            (self.api.cmd_bind_pipe)(self.cmd_buf, 1 /* COMPUTE */, pipe);
            (self.api.cmd_bind_ds)(self.cmd_buf, 1, self.pl, 0, 1, &self.ds, 0, std::ptr::null());
            let mut y_off = 0u32;
            for &(row_off, row_count) in batches {
                if row_count == 0 {
                    continue;
                }
                let pc: [u32; 4] = [cols as u32, row_off as u32, row_count as u32, y_off];
                (self.api.cmd_push)(self.cmd_buf, self.pl, 0x20, 0, 16, pc.as_ptr() as *const core::ffi::c_void);
                (self.api.cmd_dispatch)(self.cmd_buf, row_count as u32, 1, 1);
                y_off += row_count as u32;
            }
            let _ = (self.api.end_cmd_buf)(self.cmd_buf);
            let _ = (self.api.reset_fences)(self.device, 1, &self.fence);
            let si = VkSubmitInfo {
                s_type: 4, p_next: std::ptr::null(),
                wait_semaphore_count: 0, p_wait_semaphores: std::ptr::null(), p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1, p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0, p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.api.queue_submit)(self.queue, 1, &si, self.fence);
            if rc != 0 {
                return Err(format!("vkQueueSubmit batch compute failed: {}", rc));
            }
        }
        Ok(())
    }

    pub fn wait_gemv_async(&self, out: &mut [f32]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let _guard = self.io_lock.lock().unwrap();
        let rc = unsafe { (self.api.wait_fences)(self.device, 1, &self.fence, 1, u64::MAX) };
        if rc != 0 {
            return Err(format!("vkWaitForFences compute failed: {}", rc));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(self.y_buf.mapped as *const f32, out.as_mut_ptr(), out.len());
        }
        Ok(())
    }

    pub fn gemv(
        &self,
        qtype: GgmlType,
        w_buf: &VulkanBuffer,
        cols: usize,
        row_off: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        self.submit_gemv_async(qtype, w_buf, cols, row_off, out.len(), x)?;
        self.wait_gemv_async(out)
    }

    pub fn benchmark_gbps(&self, qtype: GgmlType, rows: usize, cols: usize, iters: usize) -> Result<f64, String> {
        let rb = qtype.row_bytes(cols);
        let weights = vec![0x33u8; rows * rb];
        let x = vec![0.1f32; cols];
        let mut out = vec![0.0f32; rows];
        let buf = self.upload_buffer(&weights)?;
        let res = (|| {
            self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                self.gemv(qtype, &buf, cols, 0, &x, &mut out)?;
            }
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            Ok((weights.len() as f64 * iters as f64) / dt / 1e9)
        })();
        self.free_buffer(buf);
        res
    }
}

fn find_mem_type(mp: &VkPhysicalDeviceMemoryProperties, type_bits: u32, req_flags: u32) -> Option<u32> {
    for i in 0..mp.memory_type_count.min(32) {
        if (type_bits & (1 << i)) != 0 && (mp.memory_types[i as usize].property_flags & req_flags) == req_flags {
            return Some(i);
        }
    }
    None
}

fn alloc_buffer(
    api: &VkApi,
    device: VkDispatch,
    mp: &VkPhysicalDeviceMemoryProperties,
    size: usize,
    usage: u32,
    mem_flags: u32,
) -> Result<VulkanBuffer, String> {
    let bci = VkBufferCreateInfo {
        s_type: 12, p_next: std::ptr::null(), flags: 0,
        size: size as u64, usage, sharing_mode: 0,
        queue_family_index_count: 0, p_queue_family_indices: std::ptr::null(),
    };
    let mut buf: VkHandle = 0;
    let rc = unsafe { (api.create_buffer)(device, &bci, std::ptr::null(), &mut buf) };
    if rc != 0 {
        return Err(format!("vkCreateBuffer({}) failed: {}", size, rc));
    }
    let mut mr: VkMemoryRequirements = unsafe { std::mem::zeroed() };
    unsafe { (api.get_buf_mem_req)(device, buf, &mut mr) };
    let mt = find_mem_type(mp, mr.memory_type_bits, mem_flags).ok_or_else(|| {
        unsafe { (api.destroy_buffer)(device, buf, std::ptr::null()) };
        format!("no Vulkan memory type for flags 0x{:x}", mem_flags)
    })?;
    let mai = VkMemoryAllocateInfo {
        s_type: 5, p_next: std::ptr::null(), allocation_size: mr.size,
        memory_type_index: mt, _pad: 0,
    };
    let mut mem: VkHandle = 0;
    if unsafe { (api.alloc_mem)(device, &mai, std::ptr::null(), &mut mem) } != 0 {
        unsafe { (api.destroy_buffer)(device, buf, std::ptr::null()) };
        return Err(format!("vkAllocateMemory({}) failed", mr.size));
    }
    if unsafe { (api.bind_buf_mem)(device, buf, mem, 0) } != 0 {
        unsafe {
            (api.free_mem)(device, mem, std::ptr::null());
            (api.destroy_buffer)(device, buf, std::ptr::null());
        }
        return Err("vkBindBufferMemory failed".to_string());
    }
    let mut mapped: *mut core::ffi::c_void = std::ptr::null_mut();
    if (mem_flags & 0x02) != 0 {
        let rc = unsafe { (api.map_mem)(device, mem, 0, mr.size, 0, &mut mapped) };
        if rc != 0 {
            mapped = std::ptr::null_mut();
        }
    }
    Ok(VulkanBuffer { buf, mem, len: size, mapped: mapped as *mut u8 })
}

fn destroy_buffer(api: &VkApi, device: VkDispatch, b: VulkanBuffer) {
    unsafe {
        if !b.mapped.is_null() {
            (api.unmap_mem)(device, b.mem);
        }
        if b.buf != 0 {
            (api.destroy_buffer)(device, b.buf, std::ptr::null());
        }
        if b.mem != 0 {
            (api.free_mem)(device, b.mem, std::ptr::null());
        }
    }
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        let x = std::mem::replace(&mut self.x_buf, VulkanBuffer { buf: 0, mem: 0, len: 0, mapped: std::ptr::null_mut() });
        let y = std::mem::replace(&mut self.y_buf, VulkanBuffer { buf: 0, mem: 0, len: 0, mapped: std::ptr::null_mut() });
        destroy_buffer(&self.api, self.device, x);
        destroy_buffer(&self.api, self.device, y);
        unsafe {
            for &p in self.pipelines.values() {
                (self.api.destroy_pipe)(self.device, p, std::ptr::null());
            }
            (self.api.destroy_fence)(self.device, self.fence, std::ptr::null());
            (self.api.destroy_cmd_pool)(self.device, self.cmd_pool, std::ptr::null());
            (self.api.destroy_dp)(self.device, self.dp, std::ptr::null());
            (self.api.destroy_pl)(self.device, self.pl, std::ptr::null());
            (self.api.destroy_dsl)(self.device, self.dsl, std::ptr::null());
            (self.api.destroy_device)(self.device, std::ptr::null());
            (self.api.destroy_instance)(self.instance, std::ptr::null());
        }
    }
}
