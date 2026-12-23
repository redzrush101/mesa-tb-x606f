/* SPDX-License-Identifier: MIT */

#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_physical_device.h"
#include "pvr_winsys.h"
#include "vk_instance.h"
#include "pvr_mock_helpers.h"

#include <drm-uapi/drm_fourcc.h>

struct allocation_count {
   unsigned allocs, frees;
};

static void *VKAPI_CALL
alloc_image(void *user, size_t size, size_t alignment,
            VkSystemAllocationScope scope)
{
   struct allocation_count *count = user;
   CHECK(scope == VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   void *ptr = malloc(size);
   CHECK(ptr && (uintptr_t)ptr % alignment == 0);
   count->allocs++;
   return ptr;
}

static void VKAPI_CALL
free_image(void *user, void *ptr)
{
   struct allocation_count *count = user;
   CHECK(ptr);
   count->frees++;
   free(ptr);
}

struct unknown_output {
   VkStructureType sType;
   void *pNext;
   uint32_t canary[2];
};

#define UNKNOWN_STYPE ((VkStructureType)0x70001234)
#define CANARY_A UINT32_C(0x12345678)
#define CANARY_B UINT32_C(0xfedcba98)

static void
check_unknown(const struct unknown_output *unknown, const void *next)
{
   CHECK(unknown->sType == UNKNOWN_STYPE && unknown->pNext == next);
   CHECK(unknown->canary[0] == CANARY_A && unknown->canary[1] == CANARY_B);
}

static void
check_requirements(const VkMemoryRequirements2 *out, const void *next,
                   VkDeviceSize alignment, VkDeviceSize size, uint32_t types)
{
   CHECK(out->sType == VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 && out->pNext == next);
   CHECK(out->memoryRequirements.alignment == alignment);
   CHECK(out->memoryRequirements.size == size);
   CHECK(out->memoryRequirements.memoryTypeBits == types);
}

static void
check_layout(const VkSubresourceLayout2 *out, const void *next,
             VkDeviceSize pitch, VkDeviceSize size)
{
   CHECK(out->sType == VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2 && out->pNext == next);
   CHECK(out->subresourceLayout.offset == 0);
   CHECK(out->subresourceLayout.rowPitch == pitch);
   CHECK(out->subresourceLayout.size == size);
   CHECK(out->subresourceLayout.arrayPitch == size);
   CHECK(out->subresourceLayout.depthPitch == size);
}

int main(void)
{
   struct vk_instance instance = { 0 };
   vk_object_base_init(NULL, &instance.base, VK_OBJECT_TYPE_INSTANCE);
   instance.base.client_visible = true;
   list_inithead(&instance.debug_utils.instance_callbacks);
   list_inithead(&instance.debug_utils.callbacks);
   list_inithead(&instance.debug_report.callbacks);

   struct pvr_winsys ws = { .page_size = 4096 };
   struct pvr_physical_device physical = {
      .ws = &ws, .memory.memoryTypeCount = 1, .vk.instance = &instance,
   };
   CHECK(pvr_device_info_init(&physical.dev_info, PVR_BVNC_PACK(22, 87, 104, 18)) == 0);
   vk_object_base_init(NULL, &physical.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   struct allocation_count count = { 0 };
   struct pvr_device device = {
      .pdevice = &physical,
      .vk.physical = &physical.vk,
      .vk.alloc = { .pUserData = &count, .pfnAllocation = alloc_image, .pfnFree = free_image },
   };
   vk_object_base_init(&device.vk, &device.vk.base, VK_OBJECT_TYPE_DEVICE);
   VkDevice dev = pvr_device_to_handle(&device);

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
   };
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = &mod,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 13, 7, 1 },
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   const VkDeviceImageMemoryRequirements mem_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
      .pCreateInfo = &ci,
   };
   const VkImageSubresource2 subresource = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,
      .imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
   };
   const VkDeviceImageSubresourceInfo sub_info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
      .pCreateInfo = &ci,
      .pSubresource = &subresource,
   };

   CASE("A29: requirements failure preserves unknown and dedicated output headers");
   struct unknown_output last = { UNKNOWN_STYPE, NULL, { CANARY_A, CANARY_B } };
   VkMemoryDedicatedRequirements dedicated = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
      .pNext = &last,
      .prefersDedicatedAllocation = VK_TRUE,
      .requiresDedicatedAllocation = VK_TRUE,
   };
   struct unknown_output first = { UNKNOWN_STYPE, &dedicated, { CANARY_A, CANARY_B } };
   VkMemoryRequirements2 mem = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      .pNext = &first,
      .memoryRequirements = { 1, 2, 3 },
   };
   pvr_GetDeviceImageMemoryRequirements(dev, &mem_info, &mem);
   check_requirements(&mem, &first, 0, 0, 0);
   check_unknown(&first, &dedicated);
   CHECK(dedicated.sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS);
   CHECK(dedicated.pNext == &last && !dedicated.prefersDedicatedAllocation &&
         !dedicated.requiresDedicatedAllocation);
   check_unknown(&last, NULL);

   const VkExternalMemoryImageCreateInfo external = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   mod.pNext = &external;
   mem.pNext = NULL;
   mem.memoryRequirements = (VkMemoryRequirements){ 1, 2, 3 };
   pvr_GetDeviceImageMemoryRequirements(dev, &mem_info, &mem);
   check_requirements(&mem, NULL, 0, 0, 0);
   mod.pNext = NULL;

   CASE("A30: subresource failure clears only payload");
   mod.drmFormatModifierPlaneCount = 2;
   VkSubresourceLayout2 sub = {
      .sType = VK_STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2,
      .pNext = &last,
      .subresourceLayout = { 1, 2, 3, 4, 5 },
   };
   pvr_GetDeviceImageSubresourceLayout(dev, &sub_info, &sub);
   check_layout(&sub, &last, 0, 0);
   check_unknown(&last, NULL);

   CASE("A31: invalid explicit planes fail without publishing an image");
   const VkSubresourceLayout padded = { .rowPitch = 256 };
   const VkSubresourceLayout bad_offset = { .offset = 4, .rowPitch = 256 };
   const VkSubresourceLayout bad_stride = { .rowPitch = 1 };
   const VkSubresourceLayout short_pitch = { 0 };
   const struct {
      uint64_t modifier;
      uint32_t count;
      const VkSubresourceLayout *planes;
      VkFormat format;
   } cases[] = {
      { DRM_FORMAT_MOD_INVALID, 0, NULL },
      { DRM_FORMAT_MOD_LINEAR, 0, NULL },
      { DRM_FORMAT_MOD_LINEAR, 2, NULL },
      { DRM_FORMAT_MOD_LINEAR, 1, NULL },
      { DRM_FORMAT_MOD_LINEAR, 1, &padded, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM },
      { DRM_FORMAT_MOD_LINEAR, 1, &bad_offset },
      { DRM_FORMAT_MOD_LINEAR, 1, &bad_stride },
      { DRM_FORMAT_MOD_LINEAR, 1, &short_pitch },
   };
   CHECK(!count.allocs && !count.frees);
   const VkImage canary = (VkImage)(uintptr_t)CANARY_A;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      STEP(i);
      mod.drmFormatModifier = cases[i].modifier;
      mod.drmFormatModifierPlaneCount = cases[i].count;
      mod.pPlaneLayouts = cases[i].planes;
      ci.format = cases[i].format ? cases[i].format : VK_FORMAT_R8G8B8A8_UNORM;
      VkImage image = canary;
      CHECK(pvr_CreateImage(dev, &ci, NULL, &image) ==
            VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
      CHECK(image == canary && count.allocs == i + 1 && count.frees == count.allocs);
   }

   CASE("aligned padded pitch is reported by both image query paths");
   ci.format = VK_FORMAT_R8G8B8A8_UNORM;
   mod.pPlaneLayouts = &padded;
   VkImage image = VK_NULL_HANDLE;
   CHECK(pvr_CreateImage(dev, &ci, NULL, &image) == VK_SUCCESS && image);
   pvr_GetDeviceImageSubresourceLayout(dev, &sub_info, &sub);
   check_layout(&sub, &last, 256, 1792);
   pvr_GetImageSubresourceLayout2(dev, image, &subresource, &sub);
   check_layout(&sub, &last, 256, 1792);
   mem.pNext = &last;
   pvr_GetDeviceImageMemoryRequirements(dev, &mem_info, &mem);
   check_requirements(&mem, &last, 4096, 4096, 1);
   const VkImageMemoryRequirementsInfo2 image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
      .image = image,
   };
   pvr_GetImageMemoryRequirements2(dev, &image_info, &mem);
   check_requirements(&mem, &last, 4096, 4096, 1);
   check_unknown(&last, NULL);
   pvr_DestroyImage(dev, image, NULL);
   CHECK(count.allocs == ARRAY_SIZE(cases) + 1 && count.frees == count.allocs);
   vk_object_base_finish(&device.vk.base);
   vk_object_base_finish(&physical.vk.base);
   vk_object_base_finish(&instance.base);
   return 0;
}
