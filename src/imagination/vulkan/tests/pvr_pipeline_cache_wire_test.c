/* SPDX-License-Identifier: MIT */
/* Round-trips the PVPC v1 payload through the production cache callbacks
 * without a GPU, and rejects every malformed framing it can reach.
 */

#include "pvr_device.h"
#include "pvr_mock_helpers.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline_cache.h"
#include "pvr_pipeline_cache_key.h"

#include "vk_pipeline_cache.h"
#include "vk_pipeline_layout.h"

#include <string.h>

static void *VKAPI_CALL
alloc_mock(void *user, size_t size, size_t alignment,
           VkSystemAllocationScope scope)
{
   void *ptr = malloc(size);
   CHECK(ptr && (uintptr_t)ptr % alignment == 0);
   return ptr;
}

static void VKAPI_CALL
free_mock(void *user, void *ptr)
{
   CHECK(ptr);
   free(ptr);
}

static void VKAPI_CALL
mock_get_properties(VkPhysicalDevice physical,
                    VkPhysicalDeviceProperties *properties)
{
   *properties = (VkPhysicalDeviceProperties){
      .vendorID = 0x1010,
      .deviceID = 1,
   };
}

static struct pvr_device *
make_mock_device(struct pvr_physical_device *physical)
{
   struct pvr_winsys *ws = calloc(1, sizeof(*ws));
   CHECK(ws);
   ws->page_size = 4096;

   physical->ws = ws;
   physical->memory.memoryTypeCount = 1;
   physical->vk.properties.subgroupSize = 32;
   physical->vk.properties.minSubgroupSize = 32;
   physical->vk.properties.maxSubgroupSize = 32;
   physical->vk.properties.maxColorAttachments = 8;
   physical->vk.properties.maxPerStageDescriptorInputAttachments = 4;
   physical->vk.properties.maxComputeWorkGroupSize[0] = 128;
   physical->vk.properties.maxComputeWorkGroupSize[1] = 128;
   physical->vk.properties.maxComputeWorkGroupSize[2] = 64;
   physical->vk.properties.maxComputeWorkGroupInvocations = 128;
   physical->vk.properties.maxComputeSharedMemorySize = 32768;
   CHECK(pvr_device_info_init(&physical->dev_info,
                              PVR_BVNC_PACK(22, 87, 104, 18)) == 0);
   vk_object_base_init(NULL, &physical->vk.base,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   physical->vk.dispatch_table.GetPhysicalDeviceProperties =
      mock_get_properties;

   struct pvr_device *device = calloc(1, sizeof(*device));
   CHECK(device);
   device->pdevice = physical;
   device->vk.physical = &physical->vk;
   device->vk.alloc = (VkAllocationCallbacks){
      .pfnAllocation = alloc_mock,
      .pfnFree = free_mock,
   };
   vk_object_base_init(&device->vk, &device->vk.base, VK_OBJECT_TYPE_DEVICE);
   return device;
}

static struct vk_pipeline_layout *
make_layout(struct pvr_device *device)
{
   struct vk_pipeline_layout *layout =
      vk_pipeline_layout_zalloc(&device->vk, sizeof(*layout),
                                &(VkPipelineLayoutCreateInfo){
                                   .sType =
                                      VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                });
   CHECK(layout);
   return layout;
}

/* One valid 8-byte USC group: four units, two-byte header. */
static const uint8_t good_binary[8] = { 0x04, 0x00, 0x00, 0x00,
                                       0x00, 0x00, 0x00, 0x00 };

static void
init_cs_stage(struct pvr_stage_view *view, pco_data *data)
{
   *data = (pco_data){ 0 };
   data->cs.workgroup_size[0] = 1;
   data->cs.workgroup_size[1] = 1;
   data->cs.workgroup_size[2] = 1;
   data->common.spill_info.count = 3;

   *view = (struct pvr_stage_view){
      .data = data,
      .binary = good_binary,
      .binary_size = sizeof(good_binary),
   };
}

static void
init_gfx_stages(struct pvr_stage_view stages[PVR_CACHE_GFX_SLOTS],
                pco_data data[PVR_CACHE_GFX_SLOTS])
{
   for (unsigned i = 0; i < PVR_CACHE_GFX_SLOTS; i++)
      data[i] = (pco_data){ 0 };

   data[PVR_CACHE_VS_SLOT].common.spill_info.count = 3;

   /* The fragment metadata range always has one element. */
   data[PVR_CACHE_FS_SLOT].common.shareds = 1;
   data[PVR_CACHE_FS_SLOT].common.spill_info.count = 3;
   data[PVR_CACHE_FS_SLOT].common.coeffs = 0;
   data[PVR_CACHE_FS_SLOT].fs.meta = (pco_range){ .start = 0, .count = 1 };
   data[PVR_CACHE_FS_SLOT].fs.z_replicate = (gl_frag_result)UINT32_MAX;

   for (unsigned i = 0; i < PVR_CACHE_NATIVE_SLOT; i++) {
      stages[i] = (struct pvr_stage_view){
         .data = &data[i],
         .binary = good_binary,
         .binary_size = sizeof(good_binary),
      };
   }
}

static bool
payload_serialize(struct pvr_pipeline_cache_entry *entry, struct blob *blob)
{
   blob_init(blob);
   if (!entry->base.ops->serialize)
      return false;
   return entry->base.ops->serialize(&entry->base, blob);
}

static struct pvr_pipeline_cache_entry *
payload_deserialize(struct vk_pipeline_cache *cache,
                    const blake3_hash *key,
                    const void *data, size_t size)
{
   struct blob_reader reader;

   blob_reader_init(&reader, data, size);
   struct vk_pipeline_cache_object *object =
      pvr_pipeline_cache_object_deserialize(cache, key, sizeof(*key), &reader);
   if (!object)
      return NULL;
   return container_of(object, struct pvr_pipeline_cache_entry, base);
}

static void
test_cs_roundtrip(struct pvr_device *device, struct vk_pipeline_cache *cache,
                  struct vk_pipeline_layout *layout)
{
   pco_data data;
   struct pvr_stage_view stages[PVR_CACHE_GFX_SLOTS] = { 0 };
   blake3_hash key;
   struct pvr_pipeline_key key_builder = { 0 };

   CASE("CS: insert, hit, serialize and decode");
   init_cs_stage(&stages[PVR_CACHE_CS_SLOT], &data);
   _mesa_blake3_init(&key_builder.hash);
   CHECK(pvr_pipeline_layout_key(&key_builder, device, layout));
   pvr_key_u32(&key_builder, PVR_CACHE_CS);
   pvr_key_finish(&key_builder, &key);

   pvr_pipeline_cache_insert(device, cache, &key, PVR_CACHE_CS, stages, NULL,
                             NULL, false);

   bool blocked = false;
   struct pvr_pipeline_cache_entry *entry = pvr_pipeline_cache_lookup(
      device, cache, &key, PVR_CACHE_CS, layout, false, &blocked);
   CHECK(entry && !blocked);
   CHECK(entry->base.key_size == BLAKE3_KEY_LEN);
   CHECK(!memcmp(entry->base.key_data, key, BLAKE3_KEY_LEN));
   CHECK(entry->mask == 0x1);
   CHECK(pvr_pipeline_cache_stage(entry, PVR_CACHE_CS_SLOT).binary_size ==
         sizeof(good_binary));

   struct blob blob;
   CHECK(payload_serialize(entry, &blob));
   CHECK(blob.size > 24);

   struct pvr_pipeline_cache_entry *decoded =
      payload_deserialize(cache, &key, blob.data, blob.size);
   CHECK(decoded);
   CHECK(decoded->domain == PVR_CACHE_CS && decoded->mask == 0x1);
   CHECK(decoded->stages[0].binary_size == sizeof(good_binary));
   CHECK(!memcmp(decoded->stages[0].binary, good_binary, sizeof(good_binary)));
   CHECK(decoded->stages[0].data.cs.workgroup_size[0] == 1);
   CHECK(!decoded->stages[0].stats_present);

   struct blob again;
   CHECK(payload_serialize(decoded, &again));
   CHECK(again.size == blob.size);
   CHECK(!memcmp(again.data, blob.data, blob.size));
   blob_finish(&again);

   CASE("CS: malformed framing is rejected");
   const void *saved = blob.data;

   /* Exhaust every inner truncation offset. */
   for (size_t i = 0; i < blob.size; i++) {
      STEP(i);
      CHECK(!payload_deserialize(cache, &key, saved, i));
   }

   /* One trailing byte breaks total_bytes. */
   uint8_t *trailing = malloc(blob.size + 1);
   CHECK(trailing);
   memcpy(trailing, saved, blob.size);
   trailing[blob.size] = 0;
   CHECK(!payload_deserialize(cache, &key, trailing, blob.size + 1));
   free(trailing);

   struct {
      const char *label;
      size_t offset;
      uint8_t value;
   } mutations[] = {
      { "magic", 0, 'X' },
      { "wire version", 4, 2 },
      { "key schema", 8, 7 },
      { "domain", 12, 1 },
      { "mask", 16, 0x3 },
      { "total bytes", 20, 0xff },
      { "slot bytes", 24, 0xff },
      { "slot id", 28, 1 },
      { "binary bytes", 32, 0xff },
      { "stats present", 36, 1 },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(mutations); i++) {
      STEP(i);
      uint8_t *copy = malloc(blob.size);
      CHECK(copy);
      memcpy(copy, saved, blob.size);
      copy[mutations[i].offset] = mutations[i].value;
      CHECK(!payload_deserialize(cache, &key, copy, blob.size));
      free(copy);
   }

   /* A different key is not self-authenticated by the codec, but lookup
    * misses.
    */
   blake3_hash other_key;
   memcpy(other_key, key, sizeof(key));
   other_key[0] ^= 0xff;
   blocked = false;
   CHECK(!pvr_pipeline_cache_lookup(device, cache, &other_key, PVR_CACHE_CS,
                                    layout, false, &blocked));

   blob_finish(&blob);
   vk_pipeline_cache_object_unref(&device->vk, &decoded->base);
   vk_pipeline_cache_object_unref(&device->vk, &entry->base);
}

static void
test_gfx_roundtrip(struct pvr_device *device, struct vk_pipeline_cache *cache,
                   struct vk_pipeline_layout *layout)
{
   pco_data data[PVR_CACHE_GFX_SLOTS];
   struct pvr_stage_view stages[PVR_CACHE_GFX_SLOTS] = { 0 };
   struct pvr_cache_fs_info fs = { 0 };
   blake3_hash key;
   struct pvr_pipeline_key key_builder = { 0 };

   CASE("VS/FS: insert, hit, serialize and decode");
   init_gfx_stages(stages, data);
   _mesa_blake3_init(&key_builder.hash);
   CHECK(pvr_pipeline_layout_key(&key_builder, device, layout));
   pvr_key_u32(&key_builder, PVR_CACHE_GFX);
   pvr_key_finish(&key_builder, &key);

   pvr_pipeline_cache_insert(device, cache, &key, PVR_CACHE_GFX, stages, &fs,
                             NULL, false);

   bool blocked = false;
   struct pvr_pipeline_cache_entry *entry = pvr_pipeline_cache_lookup(
      device, cache, &key, PVR_CACHE_GFX, layout, false, &blocked);
   CHECK(entry && !blocked);
   CHECK(entry->mask == 0x3);

   struct blob blob;
   CHECK(payload_serialize(entry, &blob));

   struct pvr_pipeline_cache_entry *decoded =
      payload_deserialize(cache, &key, blob.data, blob.size);
   CHECK(decoded);
   CHECK(decoded->domain == PVR_CACHE_GFX && decoded->mask == 0x3);
   CHECK(decoded->fs);
   CHECK(decoded->stages[PVR_CACHE_FS_SLOT].data.fs.meta.count == 1);

   /* Mutating the tail length breaks strict exhaustion. */
   uint8_t *copy = malloc(blob.size);
   CHECK(copy);
   memcpy(copy, blob.data, blob.size);
   const size_t tail = blob.size - 4;
   copy[tail] = 0xff;
   CHECK(!payload_deserialize(cache, &key, copy, blob.size));
   free(copy);

   blob_finish(&blob);
   vk_pipeline_cache_object_unref(&device->vk, &decoded->base);
   vk_pipeline_cache_object_unref(&device->vk, &entry->base);
}

static void
test_memory_only(struct pvr_device *device, struct vk_pipeline_cache *cache,
                 struct vk_pipeline_layout *layout)
{
   pco_data data;
   struct pvr_stage_view stages[PVR_CACHE_GFX_SLOTS] = { 0 };
   blake3_hash key;
   struct pvr_pipeline_key key_builder = { 0 };

   CASE("unsupported payload stays memory-only");
   init_cs_stage(&stages[PVR_CACHE_CS_SLOT], &data);
   /* A preamble is outside the v1 admission profile. */
   data.common.uses.preamble = true;
   data.common.preamble = (pco_range){ .start = 0, .count = 4 };

   _mesa_blake3_init(&key_builder.hash);
   CHECK(pvr_pipeline_layout_key(&key_builder, device, layout));
   pvr_key_u32(&key_builder, PVR_CACHE_CS);
   pvr_key_u32(&key_builder, 0x1234);
   pvr_key_finish(&key_builder, &key);

   pvr_pipeline_cache_insert(device, cache, &key, PVR_CACHE_CS, stages, NULL,
                             NULL, false);

   bool blocked = false;
   struct pvr_pipeline_cache_entry *entry = pvr_pipeline_cache_lookup(
      device, cache, &key, PVR_CACHE_CS, layout, false, &blocked);
   CHECK(entry && !blocked);
   CHECK(entry->base.key_size == BLAKE3_KEY_LEN + 1);
   CHECK(entry->base.ops->serialize == NULL);
   vk_pipeline_cache_object_unref(&device->vk, &entry->base);
}

int main(void)
{
   struct pvr_physical_device physical = { 0 };
   struct pvr_device *device = make_mock_device(&physical);
   struct vk_pipeline_layout *layout = make_layout(device);
   struct vk_pipeline_cache *cache =
      vk_pipeline_cache_create(&device->vk,
                               &(struct vk_pipeline_cache_create_info){
                                  .pCreateInfo = NULL,
                                  .force_enable = true,
                                  .skip_disk_cache = true,
                               },
                               NULL);
   CHECK(cache);

   test_cs_roundtrip(device, cache, layout);
   test_gfx_roundtrip(device, cache, layout);
   test_memory_only(device, cache, layout);

   vk_pipeline_cache_destroy(cache, NULL);
   vk_object_base_finish(&device->vk.base);
   vk_object_base_finish(&physical.vk.base);
   return 0;
}
