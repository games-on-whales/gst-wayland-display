#include <gst/vulkan/vulkan.h>

VkInstance
wayland_display_vk_instance (GstVulkanDevice *device)
{
  return device->instance->instance;
}

VkInstance
wayland_display_vk_instance_handle (GstVulkanInstance *instance)
{
  return instance->instance;
}

VkDevice
wayland_display_vk_device (GstVulkanDevice *device)
{
  return device->device;
}

guint32
wayland_display_vk_queue_family (GstVulkanQueue *queue)
{
  return queue->family;
}

VkImage
wayland_display_vk_image (GstMemory *memory)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory), VK_NULL_HANDLE);
  return ((GstVulkanImageMemory *) memory)->image;
}

void
wayland_display_vk_prepare_encode_image (GstMemory *memory)
{
  GstVulkanImageMemory *image;

  g_return_if_fail (gst_is_vulkan_image_memory (memory));
  image = (GstVulkanImageMemory *) memory;
  /* Preserve PR #37's fan-out contract, but make it header-checked rather than
   * writing guessed Rust byte offsets. The producer CPU-waits its write fence and
   * vulkanh26x synchronously waits encode completion before dropping the buffer. */
  if (image->barrier.parent.semaphore != VK_NULL_HANDLE) {
    /* Resolve through gst instead of calling vkDestroySemaphore directly. A direct call
     * puts libvulkan in DT_NEEDED, and ash is declared features = ["loaded"] so a missing
     * loader must stay a runtime error -- hard-linking it would break the CUDA and VA
     * builds, which never wanted Vulkan. */
    PFN_vkDestroySemaphore destroy_semaphore =
        (PFN_vkDestroySemaphore) gst_vulkan_device_get_proc_address (image->device,
        "vkDestroySemaphore");
    if (destroy_semaphore)
      destroy_semaphore (image->device->device, image->barrier.parent.semaphore, NULL);
    else
      GST_WARNING ("vkDestroySemaphore unavailable; encode-src semaphore not freed");
  }
  /* Deliberate defensive no-op: barrier.parent.queue is NULL at alloc (g_new0, never set
   * in _init), so this cannot fire from the sole call site. Kept because it states the
   * function's postcondition and matches gst's own _vk_image_mem_free. NOT a leak fix. */
  gst_clear_object (&image->barrier.parent.queue);
  image->barrier.parent.semaphore = VK_NULL_HANDLE;
  image->barrier.parent.semaphore_value = 0;
  image->barrier.image_layout = VK_IMAGE_LAYOUT_VIDEO_ENCODE_SRC_KHR;
}

/* Subresource byte layouts exist only for LINEAR images. OPTIMAL images are
 * opaque: consumers must access the VkImage, never interpret VideoMeta as a map. */
gboolean
wayland_display_vk_linear_layout (GstMemory *memory, gsize *offsets, gint *strides)
{
  GstVulkanImageMemory *image = (GstVulkanImageMemory *) memory;
  PFN_vkGetImageSubresourceLayout get_layout;
  if (image->create_info.tiling != VK_IMAGE_TILING_LINEAR)
    return FALSE;
  get_layout = (PFN_vkGetImageSubresourceLayout)
      gst_vulkan_device_get_proc_address (image->device, "vkGetImageSubresourceLayout");
  if (!get_layout)
    return FALSE;
  for (guint p = 0; p < 2; p++) {
    VkImageSubresource sub = { p == 0 ? VK_IMAGE_ASPECT_PLANE_0_BIT :
        VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0 };
    VkSubresourceLayout layout;
    get_layout (image->device->device, image->image, &sub, &layout);
    if (layout.rowPitch > G_MAXINT)
      return FALSE;
    offsets[p] = layout.offset;
    strides[p] = layout.rowPitch;
  }
  return TRUE;
}

VkQueue
wayland_display_vk_queue_handle (GstVulkanQueue *queue)
{
  return queue->queue;
}

/* Current tracked layout of a GstVulkanImageMemory. `vulkanscale` records raw
 * barriers (it does not go through GstVulkanOperation), so it has to read the real
 * oldLayout of an input image rather than assume one: a producer encode-src image
 * arrives in VIDEO_ENCODE_SRC_KHR, a generic pool image in whatever the pool's
 * initial-layout said. */
gint
wayland_display_vk_image_layout (GstMemory *memory)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory),
      VK_IMAGE_LAYOUT_UNDEFINED);
  return (gint) ((GstVulkanImageMemory *) memory)->barrier.image_layout;
}

/* The VkImageCreateInfo the memory was allocated with -- `vulkanscale` reads the
 * format (single-plane pool images view directly; multiplanar ones need per-plane
 * views) and the usage flags. */
guint32
wayland_display_vk_image_format (GstMemory *memory)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory), 0);
  return (guint32) ((GstVulkanImageMemory *) memory)->create_info.format;
}

guint32
wayland_display_vk_image_usage (GstMemory *memory)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory), 0);
  return (guint32) ((GstVulkanImageMemory *) memory)->create_info.usage;
}

/* Creation flags of a GstVulkanImageMemory. `vulkanscale` needs MUTABLE_FORMAT on a
 * multiplanar input before it may create the per-plane R8/R8G8 views its shader samples;
 * without it the view creation is undefined behaviour rather than a clean failure, so the
 * element checks this and errors out instead. */
guint32
wayland_display_vk_image_flags (GstMemory *memory)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory), 0);
  return (guint32) ((GstVulkanImageMemory *) memory)->create_info.flags;
}

/* The timeline semaphore the last writer of a GstVulkanImageMemory signals, and the value
 * it signals. NULL when the memory has none, as on our own encode-src images, whose writes
 * are waited on the CPU. */
VkSemaphore
wayland_display_vk_image_semaphore (GstMemory *memory, guint64 *value)
{
  g_return_val_if_fail (gst_is_vulkan_image_memory (memory), VK_NULL_HANDLE);
  *value = ((GstVulkanImageMemory *) memory)->barrier.parent.semaphore_value;
  return ((GstVulkanImageMemory *) memory)->barrier.parent.semaphore;
}
