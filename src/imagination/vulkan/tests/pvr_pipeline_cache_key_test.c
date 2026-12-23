/* SPDX-License-Identifier: MIT */

#include "pvr_descriptor_set.h"
#include "pvr_device.h"
#include "pvr_hw_pass.h"
#include "pvr_entrypoints.h"
#include "pvr_mock_helpers.h"
#include "pvr_pass.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline_cache_key.h"
#include "pvr_pipeline_cache_version.h"
#include "pvr_sampler.h"

#include "vk_graphics_state.h"
#include "vk_pipeline_layout.h"
#include "vk_util.h"

#include "util/mesa-blake3.h"

#include <string.h>

struct allocation_count {
   unsigned allocs, frees;
};

static void *VKAPI_CALL
alloc_mock(void *user, size_t size, size_t alignment,
           VkSystemAllocationScope scope)
{
   struct allocation_count *count = user;
   void *ptr = malloc(size);
   CHECK(ptr && (uintptr_t)ptr % alignment == 0);
   count->allocs++;
   return ptr;
}

static void VKAPI_CALL
free_mock(void *user, void *ptr)
{
   struct allocation_count *count = user;
   CHECK(ptr);
   count->frees++;
   free(ptr);
}

static struct pvr_sampler *
make_sampler(struct pvr_device *device, uint32_t palette_index,
             VkFilter filter)
{
   struct pvr_sampler *sampler = calloc(1, sizeof(*sampler));
   CHECK(sampler);
   vk_object_base_init(&device->vk, &sampler->vk.base, VK_OBJECT_TYPE_SAMPLER);

   sampler->cache_key_supported = true;
   sampler->descriptor.words[0] = (uint64_t)palette_index << 50;
   sampler->descriptor.words[1] = 0;
   sampler->descriptor.gather_words[0] = ((uint64_t)palette_index << 50) |
                                        ((uint64_t)filter << 36);
   sampler->descriptor.gather_words[1] = 0;
   sampler->descriptor.min_words[0] = (uint64_t)palette_index << 50;
   sampler->descriptor.min_words[1] = 0;

   sampler->vk.border_color = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
   sampler->vk.format = VK_FORMAT_UNDEFINED;
   sampler->vk.reduction_mode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
   return sampler;
}

static VkSampler
sampler_handle(struct pvr_sampler *sampler)
{
   return (VkSampler)(uintptr_t)sampler;
}

static struct vk_pipeline_layout *
make_pipeline_layout(struct pvr_device *device,
                     VkDescriptorSetLayout *sets, unsigned set_count,
                     const VkPushConstantRange *ranges, unsigned range_count)
{
   const VkPipelineLayoutCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = set_count,
      .pSetLayouts = sets,
      .pushConstantRangeCount = range_count,
      .pPushConstantRanges = ranges,
   };
   struct vk_pipeline_layout *layout =
      vk_pipeline_layout_zalloc(&device->vk, sizeof(*layout), &info);
   CHECK(layout);
   return layout;
}

static void
layout_digest(struct pvr_device *device,
              const struct vk_pipeline_layout *layout,
              blake3_hash digest)
{
   struct pvr_pipeline_key key = { 0 };
   blake3_hash out;

   _mesa_blake3_init(&key.hash);
   CHECK(pvr_pipeline_layout_key(&key, device, layout));
   pvr_key_finish(&key, &out);
   memcpy(digest, out, sizeof(out));
}

static bool
layout_digest_supported(struct pvr_device *device,
                        const struct vk_pipeline_layout *layout)
{
   struct pvr_pipeline_key key = { 0 };

   _mesa_blake3_init(&key.hash);
   return pvr_pipeline_layout_key(&key, device, layout);
}

static bool
digest_equal(const blake3_hash *a, const blake3_hash *b)
{
   return memcmp(a, b, sizeof(*a)) == 0;
}

static void
digest_hex(const blake3_hash *digest, char hex[BLAKE3_KEY_LEN * 2 + 1])
{
   for (unsigned i = 0; i < BLAKE3_KEY_LEN; i++)
      snprintf(&hex[i * 2], 3, "%02x", (*digest)[i]);
}

static void
check_digest(const blake3_hash *digest, const char *expected)
{
   char actual[BLAKE3_KEY_LEN * 2 + 1];

   digest_hex(digest, actual);
   if (!strcmp(actual, expected))
      return;
   fprintf(stderr, "digest mismatch: got %s expected %s\n", actual, expected);
   CHECK(!"digest mismatch");
}

static struct vk_pipeline_layout *
make_empty_layout(struct pvr_device *device)
{
   return make_pipeline_layout(device, NULL, 0, NULL, 0);
}

static void
test_layout_canonical(struct pvr_device *device)
{
   CASE("layout: empty golden digest");
   struct vk_pipeline_layout *empty = make_empty_layout(device);
   blake3_hash empty_digest;
   layout_digest(device, empty, empty_digest);
   check_digest(&empty_digest, "312b26117c1ac399bf9d24901ec28d7b50ade3a7a03f43b80d16ba1ef2a024e3");

   CASE("layout: equivalent bindings with opposite API order");
   struct pvr_sampler *sampler_a = make_sampler(device, 7, VK_FILTER_NEAREST);
   struct pvr_sampler *sampler_b = make_sampler(device, 33, VK_FILTER_NEAREST);
   VkSampler immutable_a[1] = { sampler_handle(sampler_a) };
   VkSampler immutable_b[1] = { sampler_handle(sampler_b) };
   const VkDescriptorSetLayoutBinding bindings_a[] = {
      {
         .binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .descriptorCount = 2,
         .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      },
      {
         .binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pImmutableSamplers = immutable_a,
      },
   };
   VkDescriptorSetLayoutBinding bindings_b[2];
   bindings_b[0] = bindings_a[1];
   bindings_b[0].pImmutableSamplers = immutable_b;
   bindings_b[1] = bindings_a[0];
   const VkDescriptorSetLayoutCreateInfo set_info_a = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings_a),
      .pBindings = bindings_a,
   };
   const VkDescriptorSetLayoutCreateInfo set_info_b = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings_b),
      .pBindings = bindings_b,
   };
   VkDescriptorSetLayout set_a, set_b;
   CHECK(pvr_CreateDescriptorSetLayout(pvr_device_to_handle(device), &set_info_a, NULL,
                                       &set_a) == VK_SUCCESS);
   CHECK(pvr_CreateDescriptorSetLayout(pvr_device_to_handle(device), &set_info_b, NULL,
                                       &set_b) == VK_SUCCESS);

   const VkPushConstantRange ranges_fwd[] = {
      { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = 16 },
      { .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT, .offset = 64, .size = 8 },
   };
   const VkPushConstantRange ranges_rev[] = { ranges_fwd[1], ranges_fwd[0] };
   struct vk_pipeline_layout *layout_a =
      make_pipeline_layout(device, &set_a, 1, ranges_fwd, ARRAY_SIZE(ranges_fwd));
   struct vk_pipeline_layout *layout_b =
      make_pipeline_layout(device, &set_b, 1, ranges_rev, ARRAY_SIZE(ranges_rev));
   blake3_hash digest_a, digest_b;
   layout_digest(device, layout_a, digest_a);
   layout_digest(device, layout_b, digest_b);
   check_digest(&digest_a, "960c0e6bf5c43f840aa16e0e95a216ba762d119905a1f769113a5b972cc55f1a");
   CHECK(digest_equal(&digest_a, &digest_b));

   CASE("layout: sparse set and binding gaps");
   VkDescriptorSetLayout sparse_sets[3] = { set_a, VK_NULL_HANDLE, set_b };
   struct vk_pipeline_layout *sparse =
      make_pipeline_layout(device, sparse_sets, 3, ranges_fwd,
                           ARRAY_SIZE(ranges_fwd));
   blake3_hash sparse_digest;
   layout_digest(device, sparse, sparse_digest);
   check_digest(&sparse_digest, "85448b60b99de512bd17fc2c25d7b2447b111ed9cfa01d934d07ea359b7e5f1b");
   CHECK(!digest_equal(&empty_digest, &sparse_digest));

   CASE("layout: one-field mismatches");
   struct pvr_sampler *sampler_c = make_sampler(device, 7, VK_FILTER_LINEAR);
   VkSampler immutable_c[1] = { sampler_handle(sampler_c) };
   VkDescriptorSetLayoutBinding bindings_c[2] = { bindings_a[0], bindings_a[1] };
   bindings_c[1].pImmutableSamplers = immutable_c;
   const VkDescriptorSetLayoutCreateInfo set_info_c = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = ARRAY_SIZE(bindings_c),
      .pBindings = bindings_c,
   };
   VkDescriptorSetLayout set_c;
   CHECK(pvr_CreateDescriptorSetLayout(pvr_device_to_handle(device), &set_info_c, NULL,
                                       &set_c) == VK_SUCCESS);
   struct vk_pipeline_layout *layout_c =
      make_pipeline_layout(device, &set_c, 1, ranges_fwd, ARRAY_SIZE(ranges_fwd));
   blake3_hash digest_c;
   layout_digest(device, layout_c, digest_c);
   CHECK(!digest_equal(&digest_a, &digest_c));

   const VkPushConstantRange ranges_changed[] = {
      { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = 20 },
      ranges_fwd[1],
   };
   struct vk_pipeline_layout *layout_d =
      make_pipeline_layout(device, &set_a, 1, ranges_changed,
                           ARRAY_SIZE(ranges_changed));
   blake3_hash digest_d;
   layout_digest(device, layout_d, digest_d);
   CHECK(!digest_equal(&digest_a, &digest_d));

   CASE("layout: gather/min sampler words are keyed");
   sampler_a->descriptor.gather_words[0] ^= UINT64_C(1) << 36;
   struct vk_pipeline_layout *layout_e =
      make_pipeline_layout(device, &set_a, 1, ranges_fwd, ARRAY_SIZE(ranges_fwd));
   blake3_hash digest_e;
   layout_digest(device, layout_e, digest_e);
   CHECK(!digest_equal(&digest_a, &digest_e));
   sampler_a->descriptor.gather_words[0] ^= UINT64_C(1) << 36;

   CASE("layout: unsupported inputs are not cached");
   sampler_a->cache_key_supported = false;
   struct vk_pipeline_layout *layout_f =
      make_pipeline_layout(device, &set_a, 1, ranges_fwd, ARRAY_SIZE(ranges_fwd));
   CHECK(!layout_digest_supported(device, layout_f));
   sampler_a->cache_key_supported = true;

   struct {
      VkStructureType sType;
      const void *pNext;
   } unknown = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .pNext = NULL };
   const VkDescriptorSetLayoutCreateInfo set_unknown_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &unknown,
      .bindingCount = 1,
      .pBindings = &bindings_a[0],
   };
   VkDescriptorSetLayout set_unknown;
   CHECK(pvr_CreateDescriptorSetLayout(pvr_device_to_handle(device), &set_unknown_info, NULL,
                                       &set_unknown) == VK_SUCCESS);
   struct vk_pipeline_layout *layout_g =
      make_pipeline_layout(device, &set_unknown, 1, NULL, 0);
   CHECK(!layout_digest_supported(device, layout_g));

   CASE("layout: forged stride is rejected");
   struct pvr_descriptor_set_layout *forged = calloc(1, sizeof(*forged));
   CHECK(forged);
   vk_object_base_init(&device->vk, &forged->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   forged->vk.ref_cnt = 1;
   forged->cache_key_supported = true;
   forged->bindings = calloc(1, sizeof(*forged->bindings));
   CHECK(forged->bindings);
   forged->binding_count = 1;
   forged->bindings[0] = (struct pvr_descriptor_set_layout_binding){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptor_count = 1,
      .stride = sizeof(struct pvr_buffer_descriptor) + 1,
      .offset = 0,
      .dynamic_buffer_idx = UINT32_MAX,
   };
   forged->descriptor_count = 1;
   forged->size = sizeof(struct pvr_buffer_descriptor);
   forged->stage_flags = VK_SHADER_STAGE_VERTEX_BIT;
   forged->bindings[0].stage_flags = VK_SHADER_STAGE_VERTEX_BIT;
   VkDescriptorSetLayout forged_handle =
      (VkDescriptorSetLayout)(uintptr_t)forged;
   struct vk_pipeline_layout *layout_h =
      make_pipeline_layout(device, &forged_handle, 1, NULL, 0);
   CHECK(!layout_digest_supported(device, layout_h));

   CASE("layout: push range validation");
   const VkPushConstantRange bad_zero = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 0,
   };
   const VkPushConstantRange bad_align = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 2, .size = 4,
   };
   const VkPushConstantRange bad_end = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 124, .size = 8,
   };
   const VkPushConstantRange bad_stage = {
      .stageFlags = VK_SHADER_STAGE_GEOMETRY_BIT, .offset = 0, .size = 4,
   };
   const VkPushConstantRange *bad_ranges[] = { &bad_zero, &bad_align,
                                               &bad_end, &bad_stage };
   for (unsigned i = 0; i < ARRAY_SIZE(bad_ranges); i++) {
      STEP(i);
      struct vk_pipeline_layout *bad =
         make_pipeline_layout(device, NULL, 0, bad_ranges[i], 1);
      CHECK(!layout_digest_supported(device, bad));
   }
}

static void
fill_common_device(struct pvr_device *device,
                   struct pvr_physical_device *physical)
{
   struct pvr_winsys *ws = calloc(1, sizeof(*ws));
   CHECK(ws);
   ws->page_size = 4096;

   struct allocation_count *count = calloc(1, sizeof(*count));
   CHECK(count);

   physical->ws = ws;
   physical->memory.memoryTypeCount = 1;
   physical->vk.properties.subgroupSize = 32;
   physical->vk.properties.minSubgroupSize = 32;
   physical->vk.properties.maxSubgroupSize = 32;
   physical->vk.properties.maxVertexInputBindings = 16;
   physical->vk.properties.maxVertexInputAttributes = 16;
   physical->vk.properties.maxColorAttachments = 8;
   physical->vk.properties.maxPerStageDescriptorInputAttachments = 4;
   CHECK(pvr_device_info_init(&physical->dev_info,
                              PVR_BVNC_PACK(22, 87, 104, 18)) == 0);
   vk_object_base_init(NULL, &physical->vk.base,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE);

   device->pdevice = physical;
   device->vk.physical = &physical->vk;
   device->vk.alloc = (VkAllocationCallbacks){
      .pUserData = count,
      .pfnAllocation = alloc_mock,
      .pfnFree = free_mock,
   };
   vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
}

static VkShaderModuleCreateInfo
make_module(const uint32_t *code, size_t size)
{
   return (VkShaderModuleCreateInfo){
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
}

static void
test_compute_key(struct pvr_device *device)
{
   static const uint32_t code[] = { 0x07230203, 0x00010000, 0x00000001 };
   const VkShaderModuleCreateInfo module = make_module(code, sizeof(code));
   const VkSpecializationMapEntry map = {
      .constantID = 3,
      .offset = 0,
      .size = 4,
   };
   const uint32_t spec_data = 7;
   const VkSpecializationInfo spec = {
      .mapEntryCount = 1,
      .pMapEntries = &map,
      .dataSize = sizeof(spec_data),
      .pData = &spec_data,
   };
   struct vk_pipeline_layout *layout = make_empty_layout(device);

   VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = VK_NULL_HANDLE,
      .pName = "main",
      .pNext = &module,
   };
   VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = stage,
      .basePipelineHandle = VK_NULL_HANDLE,
      .basePipelineIndex = -1,
   };

   CASE("compute: golden digest");
   blake3_hash digest, other;
   CHECK(pvr_compute_pipeline_cache_key(device, &info, 0, layout, &digest));
   check_digest(&digest, "ddeff039a5f06a687464da543755fcd4d45e502cc3cab4f2bb6b8d669bfef2b8");

   CASE("compute: entrypoint and specialization are framed");
   info.stage.pName = "main2";
   CHECK(pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   CHECK(!digest_equal(&digest, &other));
   info.stage.pName = "main";

   info.stage.pSpecializationInfo = &spec;
   CHECK(pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   CHECK(!digest_equal(&digest, &other));

   CASE("compute: invalid specialization is rejected");
   const VkSpecializationMapEntry bad_map = {
      .constantID = 1,
      .offset = 4,
      .size = 4,
   };
   const VkSpecializationInfo bad_spec = {
      .mapEntryCount = 1,
      .pMapEntries = &bad_map,
      .dataSize = 4,
      .pData = &spec_data,
   };
   info.stage.pSpecializationInfo = &bad_spec;
   CHECK(!pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   info.stage.pSpecializationInfo = NULL;

   CASE("compute: long entrypoint is rejected");
   char long_name[258];
   memset(long_name, 'a', sizeof(long_name) - 1);
   long_name[sizeof(long_name) - 1] = '\0';
   info.stage.pName = long_name;
   CHECK(!pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   info.stage.pName = "main";

   CASE("compute: unrepresented stage extension is rejected");
   struct {
      VkStructureType sType;
      const void *pNext;
   } unknown = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .pNext = NULL };
   info.stage.pNext = &unknown;
   CHECK(!pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   info.stage.pNext = &module;

   CASE("compute: debug overrides bypass the key");
   CHECK(setenv("NIR_DEBUG", "validate", 1) == 0);
   CHECK(!pvr_compute_pipeline_cache_key(device, &info, 0, layout, &other));
   CHECK(unsetenv("NIR_DEBUG") == 0);

   CASE("compute: pipeline library flags bypass the key");
   CHECK(!pvr_compute_pipeline_cache_key(device, &info,
                                         VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR,
                                         layout, &other));
   CHECK(!pvr_compute_pipeline_cache_key(device, &info, 0, NULL, &other));
}

static struct pvr_render_pass *
make_render_pass(struct pvr_device *device,
                 struct pvr_render_pass_attachment *attachment,
                 struct pvr_render_subpass *subpass,
                 struct pvr_renderpass_hwsetup *hw)
{
   struct pvr_render_pass *pass = calloc(1, sizeof(*pass));
   CHECK(pass);
   vk_object_base_init(&device->vk, &pass->base, VK_OBJECT_TYPE_RENDER_PASS);
   pass->attachment_count = 1;
   pass->attachments = attachment;
   pass->subpass_count = 1;
   pass->subpasses = subpass;
   pass->hw_setup = hw;
   return pass;
}

static void
test_graphics_key(struct pvr_device *device)
{
   static const uint32_t vs_code[] = { 0x07230203, 0x00010000, 0x0000aaaa };
   static const uint32_t fs_code[] = { 0x07230203, 0x00010000, 0x0000bbbb };
   const VkShaderModuleCreateInfo vs_module =
      make_module(vs_code, sizeof(vs_code));
   const VkShaderModuleCreateInfo fs_module =
      make_module(fs_code, sizeof(fs_code));
   VkPipelineShaderStageCreateInfo stages[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT,
         .pName = "vs_main",
         .pNext = &vs_module,
      },
      {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .pName = "fs_main",
         .pNext = &fs_module,
      },
   };
   const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };

   struct vk_vertex_input_state vi = { 0 };
   struct vk_rasterization_state rs = { 0 };
   struct vk_multisample_state ms = { 0 };
   struct vk_color_blend_state cb = { 0 };
   struct vk_multiview_state mv = { 0 };
   struct vk_render_pass_state rp = {
      .attachments = MESA_VK_RP_ATTACHMENT_COLOR_0_BIT,
      .color_attachment_count = 1,
      .color_attachment_formats = { VK_FORMAT_R8G8B8A8_UNORM },
      .depth_attachment_format = VK_FORMAT_UNDEFINED,
      .stencil_attachment_format = VK_FORMAT_UNDEFINED,
   };
   struct vk_graphics_pipeline_state state = {
      .vi = &vi,
      .rs = &rs,
      .ms = &ms,
      .cb = &cb,
      .mv = &mv,
      .rp = &rp,
   };
   BITSET_ZERO(state.dynamic);

   VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = ARRAY_SIZE(stages),
      .pStages = stages,
      .pVertexInputState = &vertex_input,
      .basePipelineHandle = VK_NULL_HANDLE,
      .basePipelineIndex = -1,
   };

   struct vk_pipeline_layout *layout = make_empty_layout(device);
   blake3_hash digest, other;

   CASE("graphics: dynamic rendering golden digest");
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &digest));
   check_digest(&digest, "029dbd453adcf00f3768ff66b813860cb202f95ff9969249a8dd50519bfc490f");

   CASE("graphics: one-field mismatches");
   ms.sample_mask = 0x3;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&digest, &other));
   ms.sample_mask = 0;

   cb.attachment_count = 1;
   cb.attachments[0].blend_enable = true;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&digest, &other));
   cb.attachment_count = 0;
   cb.attachments[0].blend_enable = false;

   vi.bindings_valid = 1;
   vi.bindings[0].divisor = 2;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&digest, &other));
   vi.bindings_valid = 0;
   vi.bindings[0].divisor = 0;

   CASE("graphics: enabled custom sample locations bypass");
   ms.sample_locations_enable = true;
   CHECK(!pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                          layout, &other));
   ms.sample_locations_enable = false;

   CASE("graphics: unrepresented nested extension bypasses");
   struct {
      VkStructureType sType;
      const void *pNext;
   } unknown = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .pNext = NULL };
   VkPipelineRasterizationStateCreateInfo rs_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = &unknown,
   };
   info.pRasterizationState = &rs_info;
   CHECK(!pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                          layout, &other));
   info.pRasterizationState = NULL;

   CASE("graphics: legacy render pass");
   struct pvr_render_pass_attachment attachment = {
      .vk_format = VK_FORMAT_R8G8B8A8_UNORM,
      .sample_count = 1,
      .aspects = VK_IMAGE_ASPECT_COLOR_BIT,
   };
   uint32_t color_attachment = 0;
   struct pvr_render_subpass subpass = {
      .color_count = 1,
      .color_attachments = &color_attachment,
      .input_count = 0,
      .depth_stencil_attachment = VK_ATTACHMENT_UNUSED,
      .view_mask = 0,
      .sample_count = 1,
   };
   struct usc_mrt_resource mrt = {
      .type = USC_MRT_RESOURCE_TYPE_OUTPUT_REG,
      .intermediate_size = 4,
      .reg = { .output_reg = 0, .offset = 0 },
   };
   struct pvr_renderpass_hwsetup_subpass hw_subpass = {
      .z_replicate = -1,
      .setup = {
         .num_render_targets = 1,
         .num_output_regs = 1,
         .num_tile_buffers = 0,
         .mrt_resources = &mrt,
      },
   };
   struct pvr_renderpass_hwsetup_render render = {
      .subpass_count = 1,
      .subpasses = &hw_subpass,
   };
   struct pvr_renderpass_hw_map map = { .render = 0, .subpass = 0 };
   struct pvr_renderpass_hwsetup hw = {
      .render_count = 1,
      .renders = &render,
      .subpass_map = &map,
   };
   struct pvr_render_pass *pass =
      make_render_pass(device, &attachment, &subpass, &hw);

   info.renderPass = (VkRenderPass)(uintptr_t)pass;
   rp.color_attachment_count = 0;
   blake3_hash legacy;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &legacy));
   CHECK(!digest_equal(&digest, &legacy));

   CASE("graphics: legacy attachment format and aspects are keyed");
   attachment.vk_format = VK_FORMAT_B8G8R8A8_UNORM;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&legacy, &other));
   attachment.vk_format = VK_FORMAT_R8G8B8A8_UNORM;

   attachment.aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&legacy, &other));
   attachment.aspects = VK_IMAGE_ASPECT_COLOR_BIT;

   subpass.view_mask = 2;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&legacy, &other));
   subpass.view_mask = 0;

   CASE("graphics: legacy MRT fields are keyed");
   mrt.reg.offset = 4;
   CHECK(pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                         layout, &other));
   CHECK(!digest_equal(&legacy, &other));
   mrt.reg.offset = 0;

   hw_subpass.setup.num_render_targets = 2;
   CHECK(!pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                          layout, &other));
   hw_subpass.setup.num_render_targets = 1;

   CASE("graphics: invalid legacy indices are rejected");
   map.render = 1;
   CHECK(!pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                          layout, &other));
   map.render = 0;

   subpass.color_attachments[0] = 1;
   CHECK(!pvr_graphics_pipeline_cache_key(device, &info, 0, &state, false,
                                          layout, &other));
   subpass.color_attachments[0] = 0;
}

static void
test_cache_uuid(struct pvr_physical_device *physical)
{
   CASE("uuid: revisions change cache UUID and disk namespace together");
   memset(physical->device_uuid, 0x5a, sizeof(physical->device_uuid));

   uint8_t uuid[32];
   pvr_get_cache_uuid(physical, uuid);

   struct mesa_blake3 ctx;
   uint8_t expected[32];
   const uint8_t revision[8] = {
      PVR_PIPELINE_CACHE_VERSION & 0xff,
      (PVR_PIPELINE_CACHE_VERSION >> 8) & 0xff,
      (PVR_PIPELINE_CACHE_VERSION >> 16) & 0xff,
      PVR_PIPELINE_CACHE_VERSION >> 24,
      PVR_PIPELINE_CACHE_WIRE_VERSION & 0xff,
      (PVR_PIPELINE_CACHE_WIRE_VERSION >> 8) & 0xff,
      (PVR_PIPELINE_CACHE_WIRE_VERSION >> 16) & 0xff,
      PVR_PIPELINE_CACHE_WIRE_VERSION >> 24,
   };

   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "cache", 5);
   _mesa_blake3_update(&ctx, physical->device_uuid,
                       sizeof(physical->device_uuid));
   _mesa_blake3_update(&ctx, revision, sizeof(revision));
   _mesa_blake3_final(&ctx, expected);
   CHECK(memcmp(uuid, expected, sizeof(uuid)) == 0);

   const uint8_t revision_wire[8] = {
      PVR_PIPELINE_CACHE_VERSION & 0xff,
      (PVR_PIPELINE_CACHE_VERSION >> 8) & 0xff,
      (PVR_PIPELINE_CACHE_VERSION >> 16) & 0xff,
      PVR_PIPELINE_CACHE_VERSION >> 24,
      (PVR_PIPELINE_CACHE_WIRE_VERSION + 1) & 0xff,
      ((PVR_PIPELINE_CACHE_WIRE_VERSION + 1) >> 8) & 0xff,
      ((PVR_PIPELINE_CACHE_WIRE_VERSION + 1) >> 16) & 0xff,
      (PVR_PIPELINE_CACHE_WIRE_VERSION + 1) >> 24,
   };
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, "cache", 5);
   _mesa_blake3_update(&ctx, physical->device_uuid,
                       sizeof(physical->device_uuid));
   _mesa_blake3_update(&ctx, revision_wire, sizeof(revision_wire));
   _mesa_blake3_final(&ctx, expected);
   CHECK(memcmp(uuid, expected, sizeof(uuid)) != 0);
}

int main(void)
{
   struct pvr_physical_device physical = { 0 };
   struct pvr_device device = { 0 };

   fill_common_device(&device, &physical);

   test_layout_canonical(&device);
   test_compute_key(&device);
   test_graphics_key(&device);
   test_cache_uuid(&physical);

   vk_object_base_finish(&device.vk.base);
   vk_object_base_finish(&physical.vk.base);
   return 0;
}
