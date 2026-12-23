/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <xf86drm.h>

#include "drm-uapi/dma-buf.h"
#include "drm-uapi/drm_fourcc.h"

#include "renderonly/renderonly.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/ralloc.h"
#include "util/simple_mtx.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_screen.h"

#include "common/pvr_device_info.h"
#include "common/pvr_rogue_format.h"
#include "pco/pco.h"
#include "pco_uscgen_programs.h"
#include "winsys/pvr_drm.h"

#include "powervr_batch.h"
#include "powervr_context.h"
#include "powervr_fb.h"
#include "powervr_fence.h"
#include "powervr_format.h"
#include "powervr_disk_cache.h"
#include "powervr_public.h"
#include "powervr_resource.h"
#include "powervr_screen.h"
#include "powervr_shader.h"
#define POWERVR_DRM_ALLOC_SCOPE PVR_DRM_ALLOC_SCOPE_INSTANCE

#define POWERVR_GENERAL_POOL_SIZE (2 * 1024 * 1024)
#define POWERVR_PDS_POOL_SIZE (1 * 1024 * 1024)
#define POWERVR_USC_POOL_SIZE (1 * 1024 * 1024)

static void *
powervr_drm_alloc_cb(UNUSED void *cookie, size_t size, size_t align,
                     UNUSED unsigned scope)
{
   void *ptr;

   if (align <= sizeof(void *))
      return malloc(size);

   if (posix_memalign(&ptr, align, size))
      return NULL;

   return ptr;
}

static void
powervr_drm_free_cb(UNUSED void *cookie, void *ptr)
{
   free(ptr);
}

static const struct pvr_drm_alloc powervr_drm_alloc = {
   .alloc = powervr_drm_alloc_cb,
   .free = powervr_drm_free_cb,
};

static const char *
powervr_screen_get_name(UNUSED struct pipe_screen *pscreen)
{
   return "powervr";
}

static const char *
powervr_screen_get_vendor(UNUSED struct pipe_screen *pscreen)
{
   return "Mesa";
}

static const char *
powervr_screen_get_device_vendor(UNUSED struct pipe_screen *pscreen)
{
   return "Imagination Technologies";
}

static int
powervr_screen_get_fd(struct pipe_screen *pscreen)
{
   return powervr_screen(pscreen)->drm_fd;
}

static bool
powervr_format_supported(enum pipe_format format)
{
   /* A color target must be representable by the PBE. This covers the
    * ES 2.0 set plus the sRGB, R/RG, packed-float, 16/32-bit float and
    * integer formats the hardware table knows.
    */
   return powervr_format_is_renderable(format);
}

static bool
powervr_is_format_supported(UNUSED struct pipe_screen *pscreen,
                            enum pipe_format format,
                            enum pipe_texture_target target,
                            unsigned sample_count,
                            unsigned storage_sample_count,
                            unsigned bind)
{
   if (MAX2(sample_count, 1) != MAX2(storage_sample_count, 1))
      return false;

   /* Raster and storage sample counts must match until implicit resolves
    * (EXT_multisampled_render_to_texture) exist. The ISP only implements
    * 2x and 4x modes on this BVNC.
    */
   if (sample_count > 1 && sample_count != 2 && sample_count != 4)
      return false;

   if (sample_count > 1 &&
       target != PIPE_TEXTURE_2D && target != PIPE_TEXTURE_2D_ARRAY)
      return false;

   if (target == PIPE_BUFFER) {
      if (bind & PIPE_BIND_DEPTH_STENCIL)
         return false;

      /* PVI passes 32-bit channels through as raw words. Let u_vbuf
       * convert scaled integers and GL_FIXED to floats, but keep pure
       * integer shader inputs bit-exact.
       */
      if (bind & PIPE_BIND_VERTEX_BUFFER) {
         if (util_format_get_max_channel_size(format) == 32 &&
             util_format_is_scaled(format))
            return false;

         switch (format) {
         case PIPE_FORMAT_R32_FIXED:
         case PIPE_FORMAT_R32G32_FIXED:
         case PIPE_FORMAT_R32G32B32_FIXED:
         case PIPE_FORMAT_R32G32B32A32_FIXED:
            return false;
         default:
            break;
         }
      }

      return true;
   }

   if (format == PIPE_FORMAT_NONE) {
      /* st_atom_framebuffer probes an attachmentless framebuffer with a
       * NONE render target to find the supported sample counts. Accept only
       * that shape; NONE stays invalid for resources, samplers and images.
       * The sample count was already checked against 1/2/4 above.
       */
      return target == PIPE_TEXTURE_2D &&
             (bind & PIPE_BIND_RENDER_TARGET) &&
             !(bind & (PIPE_BIND_SAMPLER_VIEW | PIPE_BIND_SHADER_IMAGE |
                       PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_VERTEX_BUFFER |
                       PIPE_BIND_STREAM_OUTPUT));
   }

   const struct pvr_format *pvr_format = powervr_rogue_format(format);
   if (!pvr_format)
      return false;

   if (bind & PIPE_BIND_SAMPLER_VIEW) {
      if (!(pvr_format->bind & PVR_BIND_SAMPLER_VIEW))
         return false;

      switch (target) {
      case PIPE_TEXTURE_2D:
      case PIPE_TEXTURE_2D_ARRAY:
      case PIPE_TEXTURE_CUBE:
      case PIPE_TEXTURE_CUBE_ARRAY:
      case PIPE_TEXTURE_3D:
         break;
      default:
         return false;
      }
   }

   if (bind & PIPE_BIND_SHADER_IMAGE) {
      /* Storage images are read and written through the TPU. Require a format
       * the shared table marks as image-capable: that excludes depth/stencil
       * and compressed formats, which have no writable image encoding.
       * Multisampled storage images are not part of GLES 3.1.
       */
      if (!(pvr_format->bind & PVR_BIND_STORAGE_IMAGE) || sample_count > 1)
         return false;

      switch (target) {
      case PIPE_TEXTURE_2D:
      case PIPE_TEXTURE_2D_ARRAY:
      case PIPE_TEXTURE_CUBE:
      case PIPE_TEXTURE_CUBE_ARRAY:
      case PIPE_TEXTURE_3D:
         break;
      default:
         return false;
      }
   }

   if (bind & (PIPE_BIND_RENDER_TARGET | PIPE_BIND_DEPTH_STENCIL |
               PIPE_BIND_SCANOUT | PIPE_BIND_DISPLAY_TARGET)) {
      /* Non-2D textures are sampling-only; the bind mask records what the
       * resource could be used for, not what it is used for.
       */
      if (target == PIPE_TEXTURE_2D) {
         if (bind & PIPE_BIND_DEPTH_STENCIL) {
            if (!(pvr_format->bind & PVR_BIND_DEPTH_STENCIL))
               return false;
         } else if (!powervr_format_supported(format)) {
            return false;
         }
      }
   }

   if (bind & PIPE_BIND_STREAM_OUTPUT)
      return false;

   return true;
}

static void
powervr_query_dmabuf_modifiers(UNUSED struct pipe_screen *pscreen,
                              enum pipe_format format, int max,
                              uint64_t *modifiers,
                              unsigned int *external_only,
                              int *count)
{
   if (!powervr_format_supported(format)) {
      *count = 0;
      return;
   }

   if (!modifiers) {
      *count = 1;
      return;
   }

   *count = MIN2(max, 1);
   if (*count) {
      modifiers[0] = DRM_FORMAT_MOD_LINEAR;
      if (external_only)
         external_only[0] = 0;
   }
}

static bool
powervr_is_dmabuf_modifier_supported(UNUSED struct pipe_screen *pscreen,
                                    uint64_t modifier,
                                    enum pipe_format format,
                                    bool *external_only)
{
   if (modifier != DRM_FORMAT_MOD_LINEAR ||
       !powervr_format_supported(format))
      return false;

   if (external_only)
      *external_only = false;

   return true;
}

static void
powervr_init_shader_caps(struct pipe_screen *pscreen)
{
   struct pipe_shader_caps *caps;

   caps = (struct pipe_shader_caps *)&pscreen->shader_caps[MESA_SHADER_VERTEX];
   caps->supported_irs = 1 << PIPE_SHADER_IR_NIR;
   /* PCO emits the Rogue integer ALU ops directly. Without this the GL
    * frontend keeps ints as floats and e.g. a loop bound uniform arrives in
    * the shader as 0x40a00000 instead of 5.
    */
   caps->integers = true;
   /* Engineering caps: PCO does its own allocation, so these only bound
    * what the frontend is allowed to hand us.
    */
   caps->max_instructions = 16384;
   caps->max_alu_instructions = 16384;
   caps->max_tex_instructions = 1024;
   caps->max_control_flow_depth = 8;
   caps->max_inputs = 16;
   caps->max_outputs = 16;
   caps->max_const_buffer0_size = 4096;
   /* Ordinary default-uniform block plus 12 explicit uniform blocks. */
   caps->max_const_buffers = 13;
   /* Four SSBOs plus four atomic-counter buffers (ST reserves half of the
    * bank when the driver has no hardware atomic banks), and four images.
    */
   caps->max_shader_buffers = POWERVR_MAX_SHADER_BUFFERS;
   caps->max_shader_images = POWERVR_MAX_SHADER_IMAGES;
   caps->max_hw_atomic_counters = 0;
   caps->max_hw_atomic_counter_buffers = 0;
   /* PCO carries a dynamic UBO index in descriptor lane 1. */
   caps->indirect_const_addr = true;
   caps->max_temps = 64;

   /* ES2 requires at least one texture image unit in every stage even when
    * the shader has no samplers. Texture sampling itself is not implemented
    * yet; the units are only reservable so a context can be created and
    * shaders that actually sample fail in PCO instead of asserting here.
    */
   caps->max_texture_samplers = 16;
   caps->max_sampler_views = 16;

   caps = (struct pipe_shader_caps *)&pscreen->shader_caps[MESA_SHADER_FRAGMENT];
   caps->supported_irs = 1 << PIPE_SHADER_IR_NIR;
   caps->integers = true;
   caps->max_instructions = 16384;
   caps->max_alu_instructions = 16384;
   caps->max_tex_instructions = 1024;
   caps->max_control_flow_depth = 8;
   caps->max_inputs = 16;
   caps->max_outputs = 4;
   caps->max_const_buffer0_size = 4096;
   /* Ordinary default-uniform block plus 12 explicit uniform blocks. */
   caps->max_const_buffers = 13;
   /* Four SSBOs plus four atomic-counter buffers (ST reserves half of the
    * bank when the driver has no hardware atomic banks), and four images.
    */
   caps->max_shader_buffers = POWERVR_MAX_SHADER_BUFFERS;
   caps->max_shader_images = POWERVR_MAX_SHADER_IMAGES;
   caps->max_hw_atomic_counters = 0;
   caps->max_hw_atomic_counter_buffers = 0;
   /* PCO carries a dynamic UBO index in descriptor lane 1. */
   caps->indirect_const_addr = true;
   caps->max_temps = 64;

   caps->max_texture_samplers = 16;
   caps->max_sampler_views = 16;

   caps = (struct pipe_shader_caps *)&pscreen->shader_caps[MESA_SHADER_COMPUTE];
   caps->supported_irs = 1 << PIPE_SHADER_IR_NIR;
   caps->integers = true;
   caps->max_instructions = 16384;
   caps->max_alu_instructions = 16384;
   caps->max_tex_instructions = 1024;
   caps->max_control_flow_depth = 8;
   caps->max_const_buffer0_size = 4096;
   /* Ordinary default-uniform block plus 12 explicit uniform blocks. */
   caps->max_const_buffers = 13;
   caps->indirect_const_addr = true;
   caps->max_temps = 64;
   caps->max_texture_samplers = 16;
   caps->max_sampler_views = 16;
   /* Four SSBOs plus four atomic-counter buffers, and four images. */
   caps->max_shader_buffers = POWERVR_MAX_SHADER_BUFFERS;
   caps->max_shader_images = POWERVR_MAX_SHADER_IMAGES;
   caps->max_hw_atomic_counters = 0;
   caps->max_hw_atomic_counter_buffers = 0;
}

static void
powervr_init_caps(struct powervr_screen *screen)
{
   struct pipe_caps *caps = (struct pipe_caps *)&screen->base.caps;
   const struct pvr_device_info *dev_info = pvr_drm_info(screen->drm);

   caps->uma = true;
   caps->device_type = PIPE_DEVICE_TYPE_INTEGRATED_GPU;
   caps->vendor_id = 0x1010; /* Imagination Technologies */
   caps->device_id = dev_info->ident.device_id;

   /* Compute Data Master: three-dimensional grids with 16 KiB of local
    * memory and 128 invocations per workgroup on this BVNC.
    */
   caps->compute = true;
   {
      struct pipe_compute_caps *ccaps =
         (struct pipe_compute_caps *)&screen->base.compute_caps;

      ccaps->address_bits = 64;
      ccaps->grid_dimension = 3;
      ccaps->max_grid_size[0] = 65535;
      ccaps->max_grid_size[1] = 65535;
      ccaps->max_grid_size[2] = 65535;
      ccaps->max_block_size[0] = 128;
      ccaps->max_block_size[1] = 128;
      ccaps->max_block_size[2] = 64;
      ccaps->max_threads_per_block = 128;
      ccaps->max_local_size = 16384;
      ccaps->max_compute_units = 1;
      /* One hardware subgroup is ROGUE_MAX_INSTANCES_PER_TASK (32). */
      ccaps->subgroup_sizes = 32;
      ccaps->max_subgroups = DIV_ROUND_UP(128, 32);
   }

   /* Up to four color attachments; one viewport. */
   caps->max_render_targets = 4;
   caps->max_viewports = 1;

   /* Preserve the original gl_Position for XFB before lowering clip Z. */
   caps->viewport_transform_lowered = true;

   /* Every attachment is addressed with its own extent and stride, so a
    * framebuffer may mix sizes. */
   caps->mixed_framebuffer_sizes = true;

   /* SIPF limit of this GPU. */
   caps->max_texture_2d_size = 4096;
   caps->max_varyings = 16;
   caps->max_texture_cube_levels = 13;
   caps->max_texture_3d_levels = 12;
   caps->max_texture_array_layers = 64;

   /* PIPE_TEXTURE_RECT is unsupported. */
   caps->npot_textures = true;

   /* PCO emits raw gather taps and the sampler record carries a separate
    * gather word pair at DW8, so all four components are available. Explicit
    * offset arrays stay split by the state tracker: texture_gather_offsets is
    * left false and PCO asserts they are absent.
    */
   caps->max_texture_gather_components = 4;

   /* The PPP delivers fragment coordinates with an upper-left origin and
    * half-integer pixel centers.
    */
   caps->fs_coord_origin_upper_left = true;
   caps->fs_coord_pixel_center_half_integer = true;

   caps->constant_buffer_offset_alignment = 4;
   caps->shader_buffer_offset_alignment = 4;

   /* Explicit uniform blocks are addressed through per-block records, so
    * each one can be larger than the inline default block.
    */
   caps->max_constant_buffer_size = 16384;

   /* The blit path handles format conversion, scaling and multisample
    * resolves, so let the state tracker use it for texture transfers.
    */
   caps->texture_transfer_modes = PIPE_TEXTURE_TRANSFER_BLIT;

   /* Mip levels are generated on the CPU with a box filter. */
   caps->generate_mipmap = true;

   /* PCO lowers explicit-LOD sampling and the TPU filters 16F textures. */
   caps->fragment_shader_texture_lod = true;
   caps->texture_half_float_linear = true;

   /* The NIR/GLSL frontend accepts GLSL 1.30 / ESSL 3.00 language
    * features; the GL version gate decides what is actually exposed.
    */
   caps->glsl_feature_level = 130;
   caps->essl_feature_level = 300;

   /* Fences are sync object waits; fence_fd export is implemented but import
    * is not wired up yet, so don't advertise native fence fds.
    */
   caps->native_fence_fd = false;

   /* A GLES2 context cannot be created without this extension. The M1
    * fragment shader always blends with ONE/ZERO, so the separate equation
    * entry points are accepted but have no effect until M2 lowers the real
    * blend state.
    */
   caps->blend_equation_separate = true;

   /* Instancing feeds PDS instance-rate DMA with per-element divisors and the
    * VS reads InstanceID/BaseInstance from dedicated PDS registers.
    */
   caps->vs_instanceid = true;
   caps->vertex_element_instance_divisor = true;
   caps->quads_follow_provoking_vertex_convention = true;

   /* Primitive restart is a VDM cut-index compare; the fixed GLES indices are
    * resolved by Mesa into info->restart_index and compared before the signed
    * base-vertex bias, which is what the hardware does.
    */
   caps->primitive_restart = true;
   caps->primitive_restart_fixed_index = true;

   /* Visibility counters on the VIS_TEST heap back occlusion queries. */
   caps->occlusion_query = true;

   /* Indirect draws are decoded on the CPU and replayed through the direct
    * path. Multi-draw stays off until the GPU argument stream is used.
    */
   caps->draw_indirect = true;

   /* Attachmentless framebuffers get a real HWRT dataset and an empty PBE
    * emit; the fragment shader still runs for its buffer/image side effects.
    */
   caps->framebuffer_no_attachment = true;

   /* Multisampled textures: single-level 2D and 2D-array, fetched per sample
    * with the TPU sample count, never resolved implicitly.
    */
   caps->texture_multisample = true;

   /* Transform feedback: four capture buffers, one stream. The PDS
    * stream-out programs carry up to 64 interleaved components.
    */
   caps->max_stream_output_buffers = 4;
   caps->max_stream_output_separate_components = 4;
   caps->max_stream_output_interleaved_components = 64;
   caps->stream_output_pause_resume = true;
   caps->max_vertex_streams = 1;

   screen->max_render_size = 4096;
}

/* ---------------------------------------------------------------------- */
/* Accepted writer records                                                */
/* ---------------------------------------------------------------------- */

static bool
powervr_writer_record_has_bo(const struct powervr_writer_record *record,
                             const struct pvr_drm_bo *bo)
{
   for (unsigned i = 0; i < record->count; i++) {
      if (record->bo[i] == bo)
         return true;
   }

   return false;
}

bool
powervr_writer_record_create(struct powervr_screen *screen,
                             struct powervr_batch *batch,
                             struct powervr_writer_record **out)
{
   struct powervr_writer_record *record;
   unsigned count = 0, i = 0;

   util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
      if (ref->write)
         count++;
   }

   *out = NULL;
   if (!count)
      return true;

   record = CALLOC_VARIANT_LENGTH_STRUCT(
      powervr_writer_record, count * sizeof(record->bo[0]));
   if (!record)
      return false;

   util_dynarray_foreach (&batch->bos, struct powervr_batch_bo_ref, ref) {
      if (!ref->write)
         continue;

      pvr_drm_bo_ref(ref->bo);
      record->bo[i++] = ref->bo;
   }
   record->count = i;
   screen->base.fence_reference(&screen->base, &record->fence, batch->fence);
   *out = record;
   return true;
}

void
powervr_writer_record_destroy(struct powervr_screen *screen,
                              struct powervr_writer_record *record)
{
   if (!record)
      return;

   for (unsigned i = 0; i < record->count; i++)
      pvr_drm_bo_unref(record->bo[i]);

   screen->base.fence_reference(&screen->base, &record->fence, NULL);
   FREE(record);
}

void
powervr_writer_record_insert(struct powervr_screen *screen,
                             struct powervr_writer_record *record)
{
   list_addtail(&record->link, &screen->writers);
}

/* Wait for a fence if the dma-buf publication could not be done. A completed
 * writer is a valid publication; a failed wait keeps the record pinned.
 */
static bool
powervr_publish_wait(struct pipe_fence_handle *fence)
{
   if (powervr_fence_wait(fence, OS_TIMEOUT_INFINITE, POWERVR_WAIT_PUBLISH))
      return true;

   mesa_loge("powervr: writer completion wait failed; keeping ownership");
   return false;
}

void
powervr_writer_records_prune(struct powervr_screen *screen)
{
   struct list_head done;

   list_inithead(&done);

   simple_mtx_lock(&screen->writer_lock);
   list_for_each_entry_safe (struct powervr_writer_record, record,
                             &screen->writers, link) {
      if (record->fence &&
          !powervr_fence_wait(record->fence, 0, POWERVR_WAIT_WRITER_REAP))
         continue;

      list_del(&record->link);
      list_addtail(&record->link, &done);
   }
   simple_mtx_unlock(&screen->writer_lock);

   list_for_each_entry_safe (struct powervr_writer_record, record, &done, link) {
      list_del(&record->link);
      powervr_writer_record_destroy(screen, record);
   }
}

bool
powervr_publish_bo_writers(struct powervr_screen *screen,
                           struct pvr_drm_bo *bo)
{
   struct util_dynarray fences;
   struct list_head done;
   bool ok = true;
   int bo_fd = -1;

   util_dynarray_init(&fences, NULL);
   list_inithead(&done);

   /* Snapshot under the lock: a first-time export must not miss a write that
    * was accepted just before it, or report a fence for unproven work.
    */
   simple_mtx_lock(&screen->writer_lock);
   if (p_atomic_read(&screen->submit_unproven)) {
      simple_mtx_unlock(&screen->writer_lock);
      ok = false;
      goto out;
   }
   list_for_each_entry_safe (struct powervr_writer_record, record,
                             &screen->writers, link) {
      if (!powervr_writer_record_has_bo(record, bo))
         continue;

      if (record->fence &&
          powervr_fence_wait(record->fence, 0, POWERVR_WAIT_PUBLISH)) {
         list_del(&record->link);
         list_addtail(&record->link, &done);
         continue;
      }

      struct pipe_fence_handle **fence =
         util_dynarray_grow(&fences, struct pipe_fence_handle *, 1);
      if (!fence) {
         ok = false;
         break;
      }
      *fence = NULL;
      screen->base.fence_reference(&screen->base, fence, record->fence);
   }
   simple_mtx_unlock(&screen->writer_lock);

   list_for_each_entry_safe (struct powervr_writer_record, record, &done, link) {
      list_del(&record->link);
      powervr_writer_record_destroy(screen, record);
   }

   if (!ok || !fences.size)
      goto out;

   /* A failed BO export is not an error by itself: the checked wait below is
    * the publication fallback.
    */
   const int export_ret = pvr_drm_bo_export(bo, &bo_fd);
   if (export_ret) {
      if (unlikely(screen->wait_stats))
         mesa_logi("powervr: publish fallback: BO export failed (%d)", export_ret);
      bo_fd = -1;
   }

   util_dynarray_foreach (&fences, struct pipe_fence_handle *, fence) {
      bool published = false;
      int fence_fd = bo_fd >= 0
         ? screen->base.fence_get_fd(&screen->base, *fence) : -1;

      if (bo_fd >= 0 && fence_fd < 0 && unlikely(screen->wait_stats))
         mesa_logi("powervr: publish fallback: fence export failed (errno %d)", errno);

      if (bo_fd >= 0 && fence_fd >= 0) {
         struct dma_buf_import_sync_file import = {
            .flags = DMA_BUF_SYNC_WRITE,
            .fd = fence_fd,
         };

         if (ioctl(bo_fd, DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &import) == 0)
            published = true;
         else if (unlikely(screen->wait_stats))
            mesa_logi("powervr: publish fallback: fence import failed (errno %d)", errno);
      }

      if (fence_fd >= 0)
         close(fence_fd);

      if (!published)
         ok = powervr_publish_wait(*fence) && ok;
   }

out:
   if (bo_fd >= 0)
      close(bo_fd);

   util_dynarray_foreach (&fences, struct pipe_fence_handle *, fence)
      screen->base.fence_reference(&screen->base, fence, NULL);
   util_dynarray_fini(&fences);

   return ok;
}

void
powervr_writer_records_fini(struct powervr_screen *screen)
{
   struct list_head done;

   list_inithead(&done);

   simple_mtx_lock(&screen->writer_lock);
   list_for_each_entry_safe (struct powervr_writer_record, record,
                             &screen->writers, link) {
      if (record->fence &&
          !powervr_fence_wait(record->fence, OS_TIMEOUT_INFINITE,
                              POWERVR_WAIT_IDLE)) {
         /* Cannot prove completion: retain the owners rather than free
          * memory the GPU may still write.
          */
         mesa_loge("powervr: writer completion unproven at teardown; "
                   "retaining %u BO(s)", record->count);
         continue;
      }

      list_del(&record->link);
      list_addtail(&record->link, &done);
   }
   simple_mtx_unlock(&screen->writer_lock);

   list_for_each_entry_safe (struct powervr_writer_record, record, &done, link) {
      list_del(&record->link);
      powervr_writer_record_destroy(screen, record);
   }

   simple_mtx_destroy(&screen->writer_lock);
}

/* Accounted GEM bytes would cross the soft waterline for this request. */
bool
powervr_resident_above(struct powervr_screen *screen, uint64_t request_B)
{
   uint64_t resident, projected;

   if (!screen->resident_waterline_B)
      return false;

   resident = pvr_drm_resident_bytes(screen->drm);
   projected = request_B > UINT64_MAX - resident ? UINT64_MAX
                                                 : resident + request_B;

   return projected > screen->resident_waterline_B;
}

bool
powervr_resident_recover(struct powervr_context *ctx,
                         uint64_t request_B,
                         bool alloc_failed)
{
   struct powervr_screen *screen = ctx->screen;
   const bool over = powervr_resident_above(screen, request_B);
   bool waited = false;

   if (!over && !alloc_failed)
      return false;

   simple_mtx_lock(&screen->arena_cache.lock);
   screen->arena_cache.pressure_count++;
   simple_mtx_unlock(&screen->arena_cache.lock);

   /* (1) Reap signalled render and CDM owners without blocking. */
   powervr_context_reap_completed(ctx);

   /* (2) Trim idle arena chunks and unreferenced long-lived pool blocks, then
    * this context's idle framebuffer states.
    */
   powervr_arena_trim(screen);
   powervr_pool_trim(&screen->general_pool);
   powervr_pool_trim(&screen->pds_pool);
   powervr_pool_trim(&screen->usc_pool);
   powervr_framebuffer_trim_idle(ctx);

   /* (3) Keep at most two excess submissions of either kind in flight.
    * A real allocation failure can wait for one owner below the line.
    */
   const unsigned submitted = powervr_context_submitted_count(ctx);

   if ((over && submitted > 2) || (alloc_failed && submitted > 0)) {
      simple_mtx_lock(&screen->arena_cache.lock);
      screen->arena_cache.pressure_wait_count++;
      simple_mtx_unlock(&screen->arena_cache.lock);

      waited = powervr_context_wait_oldest(ctx);
      if (!waited)
         return false;
   }

   /* (4) One more non-blocking reap/trim after the oldest retired. */
   if (waited) {
      powervr_context_reap_completed(ctx);
      powervr_arena_trim(screen);
      powervr_pool_trim(&screen->general_pool);
      powervr_pool_trim(&screen->pds_pool);
      powervr_pool_trim(&screen->usc_pool);
      powervr_framebuffer_trim_idle(ctx);
   }

   return true;
}

static bool
powervr_variant_key_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(struct powervr_variant_key)) == 0;
}

static uint32_t
powervr_variant_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(struct powervr_variant_key));
}

bool
powervr_screen_programs_init(struct powervr_screen *screen)
{
   struct pvr_drm *drm = screen->drm;
   const struct pvr_device_info *dev_info = pvr_drm_info(drm);
   const struct nir_shader_compiler_options *nir_opts;
   simple_mtx_init(&screen->program_lock, mtx_plain);
   screen->programs = _mesa_hash_table_create(NULL,
                                             powervr_variant_key_hash,
                                             powervr_variant_key_equal);

   screen->pco = pco_ctx_create(dev_info, pvr_drm_runtime(drm), screen);
   if (!screen->pco)
      return false;

   pco_freeze_perf_options(screen->pco);
   pco_ctx_setup_usclib(screen->pco, pco_usclib_0_nir,
                        sizeof(pco_usclib_0_nir));

   nir_opts = pco_nir_options();
   for (unsigned stage = 0; stage < MESA_SHADER_STAGES; stage++) {
      screen->nir_opts[stage] = *nir_opts;
      screen->nir_opts[stage].lower_uniforms_to_ubo = true;
      screen->nir_opts[stage].instance_id_includes_base_index = false;
   }
   screen->base.nir_options[MESA_SHADER_VERTEX] =
      &screen->nir_opts[MESA_SHADER_VERTEX];
   screen->base.nir_options[MESA_SHADER_FRAGMENT] =
      &screen->nir_opts[MESA_SHADER_FRAGMENT];
   screen->base.nir_options[MESA_SHADER_COMPUTE] =
      &screen->nir_opts[MESA_SHADER_COMPUTE];

   return true;
}

void
powervr_screen_programs_fini(struct powervr_screen *screen)
{
   powervr_disk_fini(screen);
   for (unsigned kind = 0; kind < POWERVR_PDS_TEMPLATE_KINDS; kind++) {
      for (unsigned shape = 0; shape < POWERVR_PDS_TEMPLATE_SHAPES; shape++)
         ralloc_free(screen->pds_templates[kind][shape]);
   }

   if (screen->programs) {
      hash_table_foreach (screen->programs, entry) {
         struct powervr_variant *variant = entry->data;

         _mesa_hash_table_remove(screen->programs, entry);
         powervr_variant_unref(NULL, variant);
      }

      _mesa_hash_table_destroy(screen->programs, NULL);
      screen->programs = NULL;
   }

   simple_mtx_destroy(&screen->program_lock);
}

static void
powervr_screen_pools_fini(struct powervr_screen *screen)
{
   powervr_screen_programs_fini(screen);
   powervr_usc_cache_fini(screen);

   /* Writer records own BO references: release them before the DRM device. */
   powervr_writer_records_fini(screen);

   powervr_sync_fini(screen);

   powervr_pool_fini(&screen->general_pool);
   powervr_pool_fini(&screen->pds_pool);
   powervr_pool_fini(&screen->usc_pool);
   powervr_arena_cache_fini(screen);

   pvr_drm_fl_destroy(screen->global_fl);
   pvr_drm_vma_unmap(screen->global_fl_vma);
   pvr_drm_vma_free(screen->global_fl_vma);
}

static void
powervr_screen_destroy(struct pipe_screen *pscreen)
{
   struct powervr_screen *screen = powervr_screen(pscreen);

   /* Some owner could not prove GPU completion at teardown. Keep the screen
    * (and the DRM instance behind it) rather than releasing storage that may
    * still be in use. This is terminal retention, not a successful free.
    */
   if (p_atomic_read(&screen->retain_on_teardown)) {
      mesa_loge("powervr: retaining the screen: in-flight ownership was "
                "never proven complete");
      return;
   }

   powervr_screen_pools_fini(screen);

   ralloc_free(screen->pco);

   pvr_drm_close(screen->drm);
   close(screen->drm_fd);

   if (screen->ro)
      screen->ro->destroy(screen->ro);

   ralloc_free(screen);
}

struct pipe_screen *
powervr_screen_create(int fd, UNUSED const struct pipe_screen_config *config,
                      struct renderonly *ro)
{
   const struct pvr_device_info *dev_info;
   struct powervr_screen *screen;
   struct pvr_drm *drm;
   int ret;

   screen = rzalloc(NULL, struct powervr_screen);
   if (!screen) {
      close(fd);
      return NULL;
   }

   screen->drm_fd = fd;
   screen->ro = ro;

   ret = pvr_drm_open_fd(fd, POWERVR_DRM_ALLOC_SCOPE, &powervr_drm_alloc, &drm);
   if (ret) {
      mesa_loge("powervr: failed to open the DRM render device (%d)", ret);
      goto err_free_screen;
   }
   screen->drm = drm;

   ret = pvr_drm_device_info_init(drm);
   if (ret) {
      mesa_loge("powervr: failed to query the device (%d)", ret);
      goto err_close_drm;
   }

   dev_info = pvr_drm_info(drm);
   /* The only supported GPU is the GE8320 (Rogue 22.87.104.18, device ID
    * 0x22104018) found in the MediaTek Helio P22/P35.
    */
   if (pvr_get_packed_bvnc(dev_info) != PVR_BVNC_PACK(22, 87, 104, 18)) {
      mesa_loge("powervr: unsupported GPU %s, only the GE8320 is supported",
                dev_info->ident.public_name);
      goto err_close_drm;
   }

   ret = pvr_drm_static_memory_fill(drm, dev_info);
   if (ret) {
      mesa_loge("powervr: failed to fill the static firmware memory (%d)",
                ret);
      goto err_close_drm;
   }

   if (!powervr_global_fl_init(screen)) {
      mesa_loge("powervr: failed to create the global free list");
      goto err_close_drm;
   }

   powervr_pool_init(&screen->general_pool, screen, DRM_PVR_HEAP_GENERAL,
                     POWERVR_GENERAL_POOL_SIZE, 64);
   powervr_pool_init(&screen->pds_pool, screen, DRM_PVR_HEAP_PDS_CODE_DATA,
                     POWERVR_PDS_POOL_SIZE, 64);
   powervr_pool_init(&screen->usc_pool, screen, DRM_PVR_HEAP_USC_CODE,
                     POWERVR_USC_POOL_SIZE, 64);

   powervr_arena_cache_init(&screen->arena_cache);

   /* Soft policy line, not a measured hardware capacity. An explicit
    * setting, including zero (proactive pressure off), overrides the
    * default; a negative value is invalid and keeps it.
    */
   screen->resident_waterline_B = 128ULL * 1024 * 1024;
   {
      const int64_t mib =
         debug_get_num_option("POWERVR_RESIDENT_WATERLINE_MIB", -1);

      /* Negative keeps the default; a value that cannot be expressed in
       * bytes is rejected rather than wrapped.
      */
      if (mib >= 0 && (uint64_t)mib <= UINT64_MAX / (1024 * 1024))
         screen->resident_waterline_B = (uint64_t)mib * 1024 * 1024;
   }

   powervr_usc_cache_init(screen);

   screen->attachment_zls =
      debug_get_bool_option("POWERVR_ATTACHMENT_ZLS", false);
   simple_mtx_init(&screen->writer_lock, mtx_plain);
   list_inithead(&screen->writers);

   if (!powervr_screen_programs_init(screen) || !powervr_sync_init(screen))
      goto err_pools;

   screen->base.destroy = powervr_screen_destroy;
   screen->base.get_name = powervr_screen_get_name;
   screen->base.get_vendor = powervr_screen_get_vendor;
   screen->base.get_device_vendor = powervr_screen_get_device_vendor;
   screen->base.get_screen_fd = powervr_screen_get_fd;
   screen->base.context_create = powervr_context_create;
   screen->base.is_format_supported = powervr_is_format_supported;
   screen->base.query_dmabuf_modifiers = powervr_query_dmabuf_modifiers;
   screen->base.is_dmabuf_modifier_supported =
      powervr_is_dmabuf_modifier_supported;

   powervr_resource_screen_init(&screen->base);
   powervr_fence_screen_init(&screen->base);

   u_init_pipe_screen_caps(&screen->base, 1);
   powervr_init_caps(screen);
   powervr_init_shader_caps(&screen->base);
   powervr_disk_init(screen);

   return &screen->base;

err_pools:
   powervr_screen_pools_fini(screen);

err_close_drm:
   pvr_drm_close(drm);

err_free_screen:
   close(fd);
   ralloc_free(screen);
   return NULL;
}
