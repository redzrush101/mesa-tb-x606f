/*
 * Copyright © 2022 Imagination Technologies Ltd.
 *
 * based in part on radv driver which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/**
 * This file implements VkQueue, VkFence, and VkSemaphore
 */

#include "pvr_queue.h"

#include <assert.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#include "pvr_cmd_buffer.h"
#include "pvr_device.h"
#include "pvr_entrypoints.h"
#include "pvr_job_compute.h"
#include "pvr_job_context.h"
#include "pvr_job_render.h"
#include "pvr_job_transfer.h"
#include "pvr_limits.h"
#include "pvr_macros.h"
#include "pvr_physical_device.h"
#include "pvr_pipeline.h"

#include "util/os_time.h"
#include "util/u_debug.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_queue.h"
#include "vk_semaphore.h"
#include "vk_sync.h"
#include "vk_sync_dummy.h"
#include "vk_util.h"

static inline enum pvr_winsys_ctx_priority
pvr_winsys_from_vk_queue_priority(const VkQueueGlobalPriority priority)
{
   switch (priority) {
   case VK_QUEUE_GLOBAL_PRIORITY_LOW:
      return PVR_WINSYS_CTX_PRIORITY_LOW;
   case VK_QUEUE_GLOBAL_PRIORITY_MEDIUM:
      return PVR_WINSYS_CTX_PRIORITY_MEDIUM;
   default:
      UNREACHABLE("Invalid queue global priority.");
   }
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit);

static VkResult pvr_queue_init(struct pvr_device *device,
                               struct pvr_queue *queue,
                               const VkDeviceQueueCreateInfo *pCreateInfo,
                               uint32_t index_in_family)
{
   struct pvr_transfer_ctx *transfer_ctx;
   struct pvr_compute_ctx *compute_ctx;
   struct pvr_compute_ctx *query_ctx;
   struct pvr_render_ctx *gfx_ctx;
   VkResult result;

   const VkDeviceQueueGlobalPriorityCreateInfo *gp =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);

   const VkQueueGlobalPriority global_priority =
      gp ? gp->globalPriority : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   if (global_priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME ||
       global_priority == VK_QUEUE_GLOBAL_PRIORITY_HIGH) {
      return VK_ERROR_NOT_PERMITTED;
   }

   *queue = (struct pvr_queue){ 0 };

   result =
      vk_queue_init(&queue->vk, &device->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   if (device->ws->features.supports_threaded_submit) {
      result = vk_queue_enable_submit_thread(&queue->vk);
      if (result != VK_SUCCESS)
         goto err_vk_queue_finish;
   }

   result = pvr_arch_transfer_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &transfer_ctx);
   if (result != VK_SUCCESS)
      goto err_vk_queue_finish;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &compute_ctx);
   if (result != VK_SUCCESS)
      goto err_transfer_ctx_destroy;

   result = pvr_arch_compute_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &query_ctx);
   if (result != VK_SUCCESS)
      goto err_compute_ctx_destroy;

   result = pvr_arch_render_ctx_create(
      device,
      pvr_winsys_from_vk_queue_priority(global_priority),
      &gfx_ctx);
   if (result != VK_SUCCESS)
      goto err_query_ctx_destroy;

   queue->device = device;
   queue->gfx_ctx = gfx_ctx;
   queue->compute_ctx = compute_ctx;
   queue->query_ctx = query_ctx;
   queue->transfer_ctx = transfer_ctx;

   queue->vk.driver_submit = pvr_driver_queue_submit;

   return VK_SUCCESS;

err_query_ctx_destroy:
   pvr_arch_compute_ctx_destroy(query_ctx);

err_compute_ctx_destroy:
   pvr_arch_compute_ctx_destroy(compute_ctx);

err_transfer_ctx_destroy:
   pvr_arch_transfer_ctx_destroy(transfer_ctx);

err_vk_queue_finish:
   vk_queue_finish(&queue->vk);

   return result;
}

VkResult pvr_arch_queues_create(struct pvr_device *device,
                                const VkDeviceCreateInfo *pCreateInfo)
{
   VkResult result;

   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for creating queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return VK_SUCCESS;
   }

   /* Check requested queue families and queues */
   assert(pCreateInfo->queueCreateInfoCount == 1);
   assert(pCreateInfo->pQueueCreateInfos[0].queueFamilyIndex == 0);
   assert(pCreateInfo->pQueueCreateInfos[0].queueCount <= PVR_MAX_QUEUES);

   const VkDeviceQueueCreateInfo *queue_create =
      &pCreateInfo->pQueueCreateInfos[0];

   device->queues = vk_alloc(&device->vk.alloc,
                             queue_create->queueCount * sizeof(*device->queues),
                             8,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device->queues)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   device->queue_count = 0;

   for (uint32_t i = 0; i < queue_create->queueCount; i++) {
      result = pvr_queue_init(device, &device->queues[i], queue_create, i);
      if (result != VK_SUCCESS)
         goto err_queues_finish;

      device->queue_count++;
   }

   return VK_SUCCESS;

err_queues_finish:
   pvr_arch_queues_destroy(device);
   return result;
}

static void pvr_destroy_owned_sync(struct pvr_device *device,
                                   struct vk_sync **slot)
{
   if (*slot) {
      vk_sync_destroy(&device->vk, *slot);
      *slot = NULL;
   }
}

static void pvr_clear_queue_syncs(struct pvr_queue *queue)
{
   for (unsigned i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      pvr_destroy_owned_sync(queue->device, &queue->next_job_wait_sync[i]);
      pvr_destroy_owned_sync(queue->device, &queue->last_job_signal_sync[i]);
   }
   pvr_destroy_owned_sync(queue->device, &queue->completion_wait_sync);
}

static void pvr_queue_finish(struct pvr_queue *queue)
{
   /* Join any submit worker before destroying its frontier and contexts. */
   vk_queue_finish(&queue->vk);
   pvr_clear_queue_syncs(queue);

   pvr_arch_render_ctx_destroy(queue->gfx_ctx);
   pvr_arch_compute_ctx_destroy(queue->query_ctx);
   pvr_arch_compute_ctx_destroy(queue->compute_ctx);
   pvr_arch_transfer_ctx_destroy(queue->transfer_ctx);
}

void pvr_arch_queues_destroy(struct pvr_device *device)
{
   if (device->pdevice->dev_info.ident.arch != PVR_DEVICE_ARCH_ROGUE) {
      pvr_finishme(
         "Missing support for destroying queues for %s architecture",
         pvr_device_arch_to_str(device->pdevice->dev_info.ident.arch));
      return;
   }

   for (uint32_t q_idx = 0; q_idx < device->queue_count; q_idx++)
      pvr_queue_finish(&device->queues[q_idx]);

   vk_free(&device->vk.alloc, device->queues);
}

struct pvr_submit_boundary {
   struct vk_sync *borrowed_tail;
   struct vk_sync *owned;
   uint32_t submitted_mask;
};

static struct vk_sync *
pvr_boundary_sync(const struct pvr_submit_boundary *boundary)
{
   return boundary->owned ? boundary->owned : boundary->borrowed_tail;
}

static struct vk_sync_wait pvr_binary_wait(struct vk_sync *sync)
{
   return (struct vk_sync_wait){ .sync = sync, .stage_mask = UINT64_MAX };
}

static void
pvr_add_binary_wait(struct vk_sync_wait *waits, uint32_t *count, struct vk_sync *sync)
{
   if (sync)
      waits[(*count)++] = pvr_binary_wait(sync);
}

/* Signal and boundary order: tails first, dormant waits next, completion last.
 * The drain and barrier use different (interleaved) orders.
 */
static uint32_t
pvr_collect_waits(const struct pvr_queue *queue, struct vk_sync_wait *waits,
                   uint32_t tails_mask, uint32_t pending_mask, bool with_completion)
{
   uint32_t count = 0;
   u_foreach_bit(stage, tails_mask)
      pvr_add_binary_wait(waits, &count, queue->last_job_signal_sync[stage]);
   u_foreach_bit(stage, pending_mask)
      pvr_add_binary_wait(waits, &count, queue->next_job_wait_sync[stage]);
   if (with_completion)
      pvr_add_binary_wait(waits, &count, queue->completion_wait_sync);
   return count;
}

static struct vk_sync **
pvr_pending_slot(struct pvr_queue *queue, unsigned stage)
{
   return stage == PVR_JOB_TYPE_MAX ? &queue->completion_wait_sync :
                                      &queue->next_job_wait_sync[stage];
}

static void pvr_append_binary_wait(struct vk_sync_wait *waits,
                                   uint32_t *count,
                                   struct vk_sync *sync)
{
   if (!sync)
      return;
   for (uint32_t i = 0; i < *count; i++) {
      if (waits[i].sync == sync)
         return;
   }
   waits[(*count)++] = pvr_binary_wait(sync);
}

static VkResult pvr_create_private_sync(struct pvr_device *device,
                                        struct vk_sync **sync)
{
   /* The runtime selects private fences by the physical winsys type. */
   return vk_sync_create(&device->vk, &device->pdevice->ws->syncobj_type,
                         0, 0, sync);
}

/* Snapshot every input before publishing the replacement. The DRM ioctl
 * captures fence references, so destroying the inputs later is safe.
 */
static VkResult pvr_join_waits(struct pvr_queue *queue,
                              struct vk_sync_wait *waits,
                              uint32_t count,
                              struct vk_sync **joined)
{
   struct pvr_device *device = queue->device;
   struct vk_sync *sync;
   VkResult result = pvr_create_private_sync(device, &sync);
   if (result != VK_SUCCESS)
      return result;

   struct vk_sync_signal signal = { .sync = sync, .stage_mask = UINT64_MAX };
   result = device->ws->ops->null_job_submit(device->ws, waits, count, &signal);
   if (result != VK_SUCCESS) {
      vk_sync_destroy(&device->vk, sync);
      return result;
   }

   *joined = sync;
   return VK_SUCCESS;
}

static VkResult pvr_prepare_job_wait(struct pvr_queue *queue,
                                     const struct pvr_submit_boundary *boundary,
                                     enum pvr_job_type stage,
                                     struct vk_sync **wait)
{
   struct vk_sync **pending = &queue->next_job_wait_sync[stage];
   *wait = *pending;
   struct vk_sync *seed = pvr_boundary_sync(boundary);
   if (!seed || (boundary->submitted_mask & BITFIELD_BIT(stage)))
      return VK_SUCCESS;

   /* Seed each context lazily, once per submit. A single tail is borrowed,
    * never aliased into an owning next[] slot. Subsequent jobs in the same
    * context inherit this dependency through FIFO ordering.
    */
   if (!*pending) {
      *wait = seed;
      return VK_SUCCESS;
   }

   struct vk_sync_wait waits[] = {
      pvr_binary_wait(*pending), pvr_binary_wait(seed),
   };
   VkResult result = pvr_join_waits(queue, waits, ARRAY_SIZE(waits), wait);
   if (result == VK_SUCCESS) {
      pvr_destroy_owned_sync(queue->device, pending);
      *pending = *wait;
   }

   return result;
}

static void pvr_update_job_syncs(struct pvr_queue *queue,
                                 struct pvr_submit_boundary *boundary,
                                 enum pvr_job_type stage,
                                 struct vk_sync *signal,
                                 bool consumed_wait)
{
   struct vk_sync **pending = &queue->next_job_wait_sync[stage];
   struct vk_sync **tail = &queue->last_job_signal_sync[stage];

   if (consumed_wait)
      pvr_destroy_owned_sync(queue->device, pending);

   if (*tail && *tail == boundary->borrowed_tail) {
      /* Other contexts in this batch may still need the old tail. */
      boundary->owned = *tail;
      boundary->borrowed_tail = NULL;
   } else {
      pvr_destroy_owned_sync(queue->device, tail);
   }

   *tail = signal;
   boundary->submitted_mask |= BITFIELD_BIT(stage);
}

static VkResult pvr_submit_render_job(struct pvr_queue *queue,
                                      struct pvr_submit_boundary *boundary,
                                      const struct pvr_sub_cmd_gfx *sub_cmd,
                                      const struct pvr_render_job *job,
                                      pvr_dev_addr_t depth_bias_table_addr)
{
   struct pvr_device *device = queue->device;
   struct vk_sync *geom_wait;
   struct vk_sync *geom_signal;
   struct vk_sync *frag_signal = NULL;
   VkResult result = pvr_prepare_job_wait(queue, boundary, PVR_JOB_TYPE_GEOM,
                                          &geom_wait);
   if (result != VK_SUCCESS)
      return result;

   result = pvr_create_private_sync(device, &geom_signal);
   if (result != VK_SUCCESS)
      return result;

   /* On this DRM winsys there is a PR kick even without a final fragment
    * kick. Track its completion on fallback paths too, including a split
    * render that fails after the first kick.
    */
   if (job->run_frag || device->ws->features.supports_async_submit_boundary) {
      result = pvr_create_private_sync(device, &frag_signal);
      if (result != VK_SUCCESS)
         goto err_geom;
   }

   /* The boundary reaches FRAG through GEOM -> PR -> final FRAG. Keep the
    * existing scoped fragment wait on the final kick, not on the paired PR.
    */
   result = pvr_arch_render_job_submit(
      queue->gfx_ctx, job, sub_cmd, depth_bias_table_addr, geom_wait,
      job->run_frag ? queue->next_job_wait_sync[PVR_JOB_TYPE_FRAG] : NULL,
      geom_signal, frag_signal);
   if (result != VK_SUCCESS)
      goto err_frag;

   pvr_update_job_syncs(queue, boundary, PVR_JOB_TYPE_GEOM, geom_signal, true);
   if (frag_signal)
      pvr_update_job_syncs(queue, boundary, PVR_JOB_TYPE_FRAG, frag_signal,
                           job->run_frag);
   return VK_SUCCESS;

err_frag:
   if (frag_signal)
      vk_sync_destroy(&device->vk, frag_signal);
err_geom:
   vk_sync_destroy(&device->vk, geom_signal);
   return result;
}

static VkResult pvr_process_graphics_cmd(struct pvr_queue *queue,
                                         struct pvr_submit_boundary *boundary,
                                         const struct pvr_sub_cmd_gfx *sub_cmd,
                                         pvr_dev_addr_t depth_bias_table_addr)
{
   u_foreach_bit (view_idx, sub_cmd->view_mask) {
      /* The recorded job can still be pending (SIMULTANEOUS_USE_BIT).
       * Submit-time view and split adjustments belong in a local snapshot.
       */
      struct pvr_render_job job = sub_cmd->job;
      VkResult result;

      job.ds.addr = PVR_DEV_ADDR_OFFSET(job.ds.addr, job.ds.layer_size *
                                      (view_idx + job.ds.base_array_layer));
      job.view_state.view_index = view_idx;

      /* Terminating geometry clears the render target cache. For split
       * submits, emit the real geometry first and terminate separately.
       */
      if (pvr_sub_cmd_gfx_requires_split_submit(sub_cmd)) {
         assert(job.geometry_terminate && job.run_frag);
         job.geometry_terminate = false;
         job.run_frag = false;
         result = pvr_submit_render_job(queue, boundary, sub_cmd, &job,
                                        depth_bias_table_addr);
         if (result != VK_SUCCESS)
            return result;

         job.geometry_terminate = true;
         job.run_frag = true;
         assert(sub_cmd->terminate_ctrl_stream);
         job.ctrl_stream_addr = sub_cmd->terminate_ctrl_stream->vma->dev_addr;
      } else if (sub_cmd->view_index_wanted) {
         job.ctrl_stream_addr.addr =
            sub_cmd->multiview_ctrl_stream->vma->dev_addr.addr +
            (view_idx * PVR_DW_TO_BYTES(sub_cmd->multiview_ctrl_stream_stride));
      }

      result = pvr_submit_render_job(queue, boundary, sub_cmd, &job,
                                     depth_bias_table_addr);
      if (result != VK_SUCCESS)
         return result;
   }

   return VK_SUCCESS;
}

static VkResult pvr_submit_simple_job(struct pvr_queue *queue,
                                     struct pvr_submit_boundary *boundary,
                                     struct pvr_sub_cmd *sub,
                                     enum pvr_job_type stage)
{
   const bool transfer = stage == PVR_JOB_TYPE_TRANSFER;
   struct vk_sync *wait, *signal;

   /* An empty transfer list produces no ioctl or completion fence. */
   if (transfer && list_is_empty(sub->transfer.transfer_cmds))
      return VK_SUCCESS;

   VkResult result = pvr_prepare_job_wait(queue, boundary, stage, &wait);
   if (result != VK_SUCCESS)
      return result;
   result = pvr_create_private_sync(queue->device, &signal);
   if (result != VK_SUCCESS)
      return result;

   if (transfer) {
      result = pvr_arch_transfer_job_submit(queue->transfer_ctx, &sub->transfer,
                                            wait, signal);
   } else {
      struct pvr_compute_ctx *ctx = stage == PVR_JOB_TYPE_QUERY ? queue->query_ctx :
                                                                  queue->compute_ctx;
      result = pvr_arch_compute_job_submit(ctx, &sub->compute, wait, signal);
   }

   if (result == VK_SUCCESS)
      pvr_update_job_syncs(queue, boundary, stage, signal, true);
   else
      vk_sync_destroy(&queue->device->vk, signal);
   return result;
}

/* Publish a batch of private waits only after every join has succeeded.
 * Sources and destinations may overlap, so the old slots remain live
 * until the final ioctl has captured its inputs. */
static void
pvr_finish_waits(struct pvr_queue *queue,
                 struct vk_sync *pending[PVR_JOB_TYPE_MAX + 1],
                 uint32_t destinations, VkResult result)
{
   u_foreach_bit (stage, destinations) {
      if (result == VK_SUCCESS)
         SWAP(*pvr_pending_slot(queue, stage), pending[stage]);
      pvr_destroy_owned_sync(queue->device, &pending[stage]);
   }
}

static VkResult
pvr_submit_barrier(struct pvr_queue *queue, uint32_t src_mask, uint32_t dst_mask)
{
   struct vk_sync_wait waits[2 * PVR_JOB_TYPE_MAX + 1];
   struct vk_sync *pending[PVR_JOB_TYPE_MAX + 1] = { 0 };
   uint32_t src_count = 0;
   VkResult result = VK_SUCCESS;

   assert(!(src_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));
   assert(!(dst_mask &
            ~(PVR_PIPELINE_STAGE_ALL_BITS | PVR_PIPELINE_STAGE_QUERY_BIT)));

   u_foreach_bit (stage, src_mask) {
      pvr_append_binary_wait(waits, &src_count, queue->last_job_signal_sync[stage]);
   }
   if (src_count == 0)
      return VK_SUCCESS;

   /* The masks can overlap. Snapshot all destinations before replacing
    * any slot that also supplied an input to the barrier.
    */
   u_foreach_bit (stage, dst_mask) {
      uint32_t count = src_count;
      pvr_append_binary_wait(waits, &count, queue->next_job_wait_sync[stage]);
      result = pvr_join_waits(queue, waits, count, &pending[stage]);
      if (result != VK_SUCCESS)
         break;
   }

   pvr_finish_waits(queue, pending, dst_mask, result);
   return result;
}

static VkResult
pvr_process_event_cmd_set_or_reset(struct pvr_device *device,
                                   struct pvr_queue *queue,
                                   struct pvr_sub_cmd_event_set_reset *sub_cmd,
                                   const enum pvr_event_state new_event_state)
{
   /* Not PVR_JOB_TYPE_MAX since that also includes
    * PVR_JOB_TYPE_QUERY so no stage in the src mask.
    */
   struct vk_sync_wait waits[PVR_NUM_SYNC_PIPELINE_STAGES];
   struct vk_sync *signal_sync;
   assert(!(sub_cmd->wait_for_stage_mask & ~PVR_PIPELINE_STAGE_ALL_BITS));
   uint32_t count = pvr_collect_waits(queue, waits, sub_cmd->wait_for_stage_mask,
                                      0, false);
   VkResult result = pvr_join_waits(queue, waits, count, &signal_sync);
   if (result != VK_SUCCESS)
      return result;

   pvr_destroy_owned_sync(device, &sub_cmd->event->sync);
   sub_cmd->event->sync = signal_sync;
   sub_cmd->event->state = new_event_state;

   return VK_SUCCESS;
}

/**
 * \brief Process an event sub command of wait type.
 *
 * This sets up barrier syncobjs to create a dependency from the event syncobjs
 * onto the next job submissions.
 *
 * The barriers are setup by taking into consideration each event's dst stage
 * mask so this is in line with vkCmdWaitEvents2().
 *
 * \param[in] device                       Device to create the syncobjs on.
 * \param[in] sub_cmd                      Sub command to process.
 * \param[in,out] barriers                 Current barriers as input. Barriers
 *                                         for the next jobs as output.
 * \parma[in,out] per_cmd_buffer_syncobjs  Completion syncobjs for the command
 *                                         buffer being processed.
 */
static VkResult
pvr_process_event_cmd_wait(struct pvr_device *device,
                           struct pvr_queue *queue,
                           struct pvr_sub_cmd_event_wait *sub_cmd)
{
   uint32_t dst_mask = 0;
   VkResult result;

   STACK_ARRAY(struct vk_sync_wait, waits, sub_cmd->count + 1);
   if (!waits)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   for (uint32_t i = 0; i < sub_cmd->count; i++)
      dst_mask |= sub_cmd->wait_at_stage_masks[i];

   u_foreach_bit (stage, dst_mask) {
      struct vk_sync *signal_sync;
      uint32_t wait_count = 0;

      for (uint32_t i = 0; i < sub_cmd->count; i++) {
         if (!(sub_cmd->wait_at_stage_masks[i] & BITFIELD_BIT(stage)))
            continue;
         struct pvr_event *event = sub_cmd->events[i];
         if (!event->sync && event->state != PVR_EVENT_STATE_SET_BY_HOST) {
            result = vk_errorf(device, VK_ERROR_DEVICE_LOST,
                               "Device event wait has no fence payload");
            goto err_free_waits;
         }
         pvr_append_binary_wait(waits, &wait_count, event->sync);
      }

      if (!wait_count)
         continue;

      if (queue->next_job_wait_sync[stage])
         waits[wait_count++] = pvr_binary_wait(queue->next_job_wait_sync[stage]);
      assert(wait_count <= sub_cmd->count + 1);

      result = pvr_join_waits(queue, waits, wait_count, &signal_sync);
      if (result != VK_SUCCESS)
         goto err_free_waits;

      pvr_destroy_owned_sync(device, &queue->next_job_wait_sync[stage]);
      queue->next_job_wait_sync[stage] = signal_sync;
   }

   STACK_ARRAY_FINISH(waits);

   return VK_SUCCESS;

err_free_waits:
   STACK_ARRAY_FINISH(waits);

   return result;
}

static VkResult pvr_process_event_cmd(struct pvr_device *device,
                                      struct pvr_queue *queue,
                                      struct pvr_sub_cmd_event *sub_cmd)
{
   switch (sub_cmd->type) {
   case PVR_EVENT_TYPE_SET:
   case PVR_EVENT_TYPE_RESET:
      return pvr_process_event_cmd_set_or_reset(
         device, queue, &sub_cmd->set_reset,
         sub_cmd->type == PVR_EVENT_TYPE_SET ? PVR_EVENT_STATE_SET_BY_DEVICE :
                                              PVR_EVENT_STATE_RESET_BY_DEVICE);
   case PVR_EVENT_TYPE_WAIT:
      return pvr_process_event_cmd_wait(device, queue, &sub_cmd->wait);
   case PVR_EVENT_TYPE_BARRIER:
      return pvr_submit_barrier(queue, sub_cmd->barrier.wait_for_stage_mask,
                                sub_cmd->barrier.wait_at_stage_mask);
   default:
      UNREACHABLE("Invalid event sub-command type.");
   };
}

struct pvr_suspended_data {
   struct pvr_rt_dataset **rts;
   pvr_dev_addr_t depth_bias_table_addr;
   bool frag_uses_atomic_ops;
   bool disable_compute_overlap;
   bool get_vis_results;
   const struct pvr_query_pool *query_pool;
};

static VkResult pvr_process_cmd_buffer(struct pvr_device *device,
                                       struct pvr_queue *queue,
                                       struct pvr_submit_boundary *boundary,
                                       struct pvr_cmd_buffer *cmd_buffer,
                                       struct pvr_suspended_data *suspended_data)
{
   VkResult result;

   list_for_each_entry_safe (struct pvr_sub_cmd,
                             sub_cmd,
                             &cmd_buffer->sub_cmds,
                             link) {
      switch (sub_cmd->type) {
      case PVR_SUB_CMD_TYPE_GRAPHICS: {
         pvr_dev_addr_t depth_bias_table_addr =
            sub_cmd->gfx.job.depth_bias_table_addr;
         if (sub_cmd->is_resume && !depth_bias_table_addr.addr &&
             suspended_data->depth_bias_table_addr.addr)
            depth_bias_table_addr = suspended_data->depth_bias_table_addr;
         /* If the fragment job utilizes queries, for data integrity
          * it needs to wait for the query to be processed.
          */
         if (sub_cmd->gfx.has_query) {
            result = pvr_submit_barrier(queue, PVR_PIPELINE_STAGE_QUERY_BIT,
                                        PVR_PIPELINE_STAGE_FRAG_BIT);
            if (result != VK_SUCCESS)
               break;
         }

         if (sub_cmd->gfx.wait_on_previous_transfer) {
            result = pvr_submit_barrier(queue, PVR_PIPELINE_STAGE_TRANSFER_BIT,
                                        PVR_PIPELINE_STAGE_FRAG_BIT);
            if (result != VK_SUCCESS)
               break;
         }

         const struct pvr_sub_cmd_gfx *gfx = &sub_cmd->gfx;
         struct pvr_sub_cmd_gfx resumed_gfx;
         if (sub_cmd->is_resume) {
            resumed_gfx = *gfx;
            resumed_gfx.job.view_state.rt_datasets = suspended_data->rts;
            resumed_gfx.job.frag_uses_atomic_ops |=
               suspended_data->frag_uses_atomic_ops;
            resumed_gfx.job.disable_compute_overlap |=
               suspended_data->disable_compute_overlap;
            resumed_gfx.job.get_vis_results |= suspended_data->get_vis_results;
            if (!resumed_gfx.query_pool) {
               resumed_gfx.query_pool = suspended_data->query_pool;
            } else if (suspended_data->query_pool &&
                       resumed_gfx.query_pool != suspended_data->query_pool) {
               pvr_finishme(
                  "Emit a barrier between suspending and resuming jobs with different query pools");
            }
            gfx = &resumed_gfx;
         }

         if (sub_cmd->is_suspend) {
            *suspended_data = (struct pvr_suspended_data){
               .depth_bias_table_addr = depth_bias_table_addr,
               .rts = gfx->job.view_state.rt_datasets,
               .frag_uses_atomic_ops = gfx->job.frag_uses_atomic_ops,
               .disable_compute_overlap = gfx->job.disable_compute_overlap,
               .get_vis_results = gfx->job.get_vis_results,
               .query_pool = gfx->query_pool,
            };
         } else {
            *suspended_data = (struct pvr_suspended_data){ 0 };
         }

         assert(gfx->job.view_state.rt_datasets);
         result = pvr_process_graphics_cmd(queue, boundary, gfx,
                                           depth_bias_table_addr);
         break;
      }

      case PVR_SUB_CMD_TYPE_COMPUTE:
         result = pvr_submit_simple_job(queue, boundary, sub_cmd, PVR_JOB_TYPE_COMPUTE);
         break;

      case PVR_SUB_CMD_TYPE_TRANSFER: {
         const bool serialize_with_frag = sub_cmd->transfer.serialize_with_frag;

         if (serialize_with_frag) {
            result = pvr_submit_barrier(queue, PVR_PIPELINE_STAGE_FRAG_BIT,
                                        PVR_PIPELINE_STAGE_TRANSFER_BIT);
            if (result != VK_SUCCESS)
               break;
         }

         result = pvr_submit_simple_job(queue, boundary, sub_cmd, PVR_JOB_TYPE_TRANSFER);
         if (result == VK_SUCCESS && serialize_with_frag)
            result = pvr_submit_barrier(queue, PVR_PIPELINE_STAGE_TRANSFER_BIT,
                                        PVR_PIPELINE_STAGE_FRAG_BIT);

         break;
      }

      case PVR_SUB_CMD_TYPE_QUERY:
         result = pvr_submit_simple_job(queue, boundary, sub_cmd, PVR_JOB_TYPE_QUERY);
         break;

      case PVR_SUB_CMD_TYPE_EVENT:
         result = pvr_process_event_cmd(device, queue, &sub_cmd->event);
         break;

      default:
         mesa_loge("Unsupported sub-command type %d", sub_cmd->type);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      if (result != VK_SUCCESS)
         return result;

      p_atomic_inc(&device->global_cmd_buffer_submit_count);
   }

   return VK_SUCCESS;
}

static VkResult pvr_clear_last_submits_syncs(struct pvr_queue *queue)
{
   struct vk_sync_wait waits[PVR_JOB_TYPE_MAX * 2 + 1];
   uint32_t wait_count = 0;
   VkResult result;

   for (uint32_t i = 0; i < PVR_JOB_TYPE_MAX; i++) {
      pvr_add_binary_wait(waits, &wait_count, queue->next_job_wait_sync[i]);
      pvr_add_binary_wait(waits, &wait_count, queue->last_job_signal_sync[i]);
   }
   pvr_add_binary_wait(waits, &wait_count, queue->completion_wait_sync);

   result = vk_sync_wait_many(&queue->device->vk,
                              wait_count,
                              waits,
                              VK_SYNC_WAIT_COMPLETE,
                              UINT64_MAX);

   if (result != VK_SUCCESS)
      return vk_error(queue, result);

   pvr_clear_queue_syncs(queue);
   return VK_SUCCESS;
}

static VkResult pvr_process_queue_signals(struct pvr_queue *queue,
                                         const struct vk_queue_submit *submit)
{
   struct pvr_device *device = queue->device;
   struct pvr_winsys *ws = device->ws;
   VkResult result = VK_SUCCESS;

   for (uint32_t i = 0; i < submit->signal_count; i++) {
      struct vk_sync_signal *signal = &submit->signals[i];
      struct vk_sync_wait waits[2 * PVR_JOB_TYPE_MAX + 1];
      const uint32_t scope = pvr_stage_mask_src(signal->stage_mask);
      const bool all = scope == PVR_PIPELINE_STAGE_ALL_BITS;
      const uint32_t stages = scope | (scope ? PVR_PIPELINE_STAGE_QUERY_BIT : 0);

      /* Signals must also see deferred waits with no matching job. */
      const uint32_t count =
         pvr_collect_waits(queue, waits, stages, stages, all);

      result = ws->ops->null_job_submit(ws, waits, count, signal);
      if (result != VK_SUCCESS)
         break;
   }

   return result;
}

static uint32_t
pvr_wait_destinations(const struct vk_sync_wait *wait)
{
   uint32_t stages = pvr_stage_mask_dst(wait->stage_mask);
   if (!stages)
      return BITFIELD_BIT(PVR_JOB_TYPE_MAX); /* Completion-only (e.g. NONE). */
   if (stages == PVR_PIPELINE_STAGE_ALL_BITS)
      stages |= PVR_PIPELINE_STAGE_QUERY_BIT;
   return stages;
}

static VkResult pvr_process_queue_waits(struct pvr_queue *queue,
                                        const struct vk_queue_submit *submit)
{
   struct vk_sync *pending[PVR_JOB_TYPE_MAX + 1] = { 0 };
   const uint64_t capacity = (uint64_t)submit->wait_count + 1;
   /* Preserve the wait array's stack fast path. For large batches, put
    * the scope bytes after the waits in the same heap allocation. */
   const bool on_stack = capacity <= STACK_ARRAY_SIZE;
   const uint64_t storage = capacity + (on_stack ? 0 :
      DIV_ROUND_UP((uint64_t)submit->wait_count, sizeof(struct vk_sync_wait)));
   VkResult result = VK_SUCCESS;

   if (capacity > UINT32_MAX || storage > SIZE_MAX / sizeof(struct vk_sync_wait))
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
   STACK_ARRAY(struct vk_sync_wait, waits, (size_t)storage);
   if (!waits)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   STATIC_ASSERT(ARRAY_SIZE(pending) <= CHAR_BIT);
   unsigned char local_scopes[STACK_ARRAY_SIZE];
   unsigned char *scopes = on_stack ? local_scopes : (unsigned char *)(waits + capacity);
   uint32_t destinations = 0;
   for (uint32_t j = 0; j < submit->wait_count; j++) {
      scopes[j] = pvr_wait_destinations(&submit->waits[j]);
      destinations |= scopes[j];
   }

   u_foreach_bit (i, destinations) {
      uint32_t count = 0;
      for (uint32_t j = 0; j < submit->wait_count; j++) {
         if (scopes[j] & BITFIELD_BIT(i))
            waits[count++] = submit->waits[j];
      }
      pvr_add_binary_wait(waits, &count, *pvr_pending_slot(queue, i));
      result = pvr_join_waits(queue, waits, count, &pending[i]);
      if (result != VK_SUCCESS)
         break;
   }

   pvr_finish_waits(queue, pending, destinations, result);
   STACK_ARRAY_FINISH(waits);
   return result;
}

static VkResult pvr_driver_queue_submit(struct vk_queue *queue,
                                        struct vk_queue_submit *submit)
{
   struct pvr_queue *q = container_of(queue, struct pvr_queue, vk);
   struct pvr_device *device = q->device;
   struct pvr_submit_boundary boundary = { 0 };
   struct pvr_suspended_data suspended = { 0 };
   VkResult result;

   result = pvr_clear_last_submits_syncs(q);
   if (result != VK_SUCCESS)
      goto fail_prepare;

   if (submit->wait_count) {
      result = pvr_process_queue_waits(q, submit);
      if (result != VK_SUCCESS)
         goto fail_prepare;
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; i++) {
      result = pvr_process_cmd_buffer(
         device, q, &boundary,
         container_of(submit->command_buffers[i], struct pvr_cmd_buffer, vk),
         &suspended);
      if (result != VK_SUCCESS)
         goto fail_submit;
   }
   assert(suspended.rts == NULL && "suspended graphics job never resumed");

   result = pvr_process_queue_signals(q, submit);
   if (result != VK_SUCCESS)
      goto fail_submit;
   goto out;

fail_submit:
   /* A CB or transfer pass may already be queued, or a public signal
    * published. Do not retry or wait forever on a partially accepted batch;
    * keep its published private fences for lost-device teardown.
    */
   result = vk_queue_set_lost(queue, "PowerVR queue submission failed (%d)", result);
fail_prepare:
out:
   pvr_destroy_owned_sync(device, &boundary.owned);
   return result;
}

VkResult PVR_PER_ARCH(QueueBindSparse)(VkQueue _queue,
                                       uint32_t bindInfoCount,
                                       const VkBindSparseInfo *pBindInfo,
                                       VkFence fence)
{
   return VK_SUCCESS;
}
