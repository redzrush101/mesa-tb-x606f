/* SPDX-License-Identifier: MIT */
/* Compile the production queue and vk_sync code; mock syncobj and job edges. */
#include "../pvr_arch_queue.c"
#include "pvr_mock_helpers.h"

#define EXTERNAL BITFIELD64_BIT(63)

struct mock_sync {
   struct vk_sync vk;
   uint64_t deps, value;
   bool available;
};

static unsigned live, jobs, drains, last_wait_count;
static bool fail_render, fail_drain;
static unsigned null_jobs, fail_null_job, last_null_wait_count;
static uint64_t seen[PVR_JOB_TYPE_MAX], fifo[PVR_JOB_TYPE_MAX], completed;
static const struct pvr_render_job *recorded;
static struct pvr_compute_ctx compute, query;

static uint64_t deps(struct vk_sync *sync, uint64_t value)
{
   if (!sync)
      return 0;
   struct mock_sync *m = container_of(sync, struct mock_sync, vk);
   CHECK(sync->type && m->available && m->value == value);
   return m->deps;
}

static void publish(struct vk_sync *sync, uint64_t dependencies, uint64_t value)
{
   CHECK(sync && sync->type);
   struct mock_sync *m = container_of(sync, struct mock_sync, vk);
   m->deps = dependencies;
   m->value = value;
   m->available = true;
}

static VkResult syncobj_init(UNUSED struct vk_device *device,
                             struct vk_sync *sync,
                             UNUSED uint64_t initial_value)
{
   live++;
   return VK_SUCCESS;
}

static void syncobj_finish(UNUSED struct vk_device *device,
                           UNUSED struct vk_sync *sync)
{
   CHECK(live > 0);
   live--;
}

static VkResult syncobj_wait_many(struct vk_device *device,
                                  uint32_t count, const struct vk_sync_wait *waits,
                                  enum vk_sync_wait_flags flags, uint64_t deadline)
{
   CHECK(flags == VK_SYNC_WAIT_COMPLETE && deadline == UINT64_MAX);
   drains++;
   last_wait_count = count;
   if (fail_drain)
      return VK_ERROR_DEVICE_LOST;
   for (unsigned i = 0; i < count; i++) {
      CHECK(waits[i].sync->type == device->physical->supported_sync_types[0]);
      completed |= deps(waits[i].sync, waits[i].wait_value);
   }
   return VK_SUCCESS;
}

static const struct vk_sync_type mock_syncobj_type = {
   .size = sizeof(struct mock_sync),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_CPU_WAIT,
   .init = syncobj_init,
   .finish = syncobj_finish,
   .wait_many = syncobj_wait_many,
};

static VkResult null_submit(UNUSED struct pvr_winsys *ws,
                            struct vk_sync_wait *waits, uint32_t count,
                            struct vk_sync_signal *signal)
{
   null_jobs++;
   last_null_wait_count = count;
   if (null_jobs == fail_null_job)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   uint64_t dependencies = 0;
   for (unsigned i = 0; i < count; i++)
      dependencies |= deps(waits[i].sync, waits[i].wait_value);
   publish(signal->sync, dependencies, signal->signal_value);
   return VK_SUCCESS;
}

static uint64_t job(enum pvr_job_type stage, uint64_t dependencies)
{
   CHECK(jobs < 63);
   seen[stage] = dependencies;
   fifo[stage] |= dependencies | BITFIELD64_BIT(jobs++);
   return fifo[stage];
}

VkResult pvr_arch_render_job_submit(UNUSED struct pvr_render_ctx *ctx,
                                    const struct pvr_render_job *render,
                                    const struct pvr_sub_cmd_gfx *sub,
                                    UNUSED pvr_dev_addr_t bias,
                                    struct vk_sync *geom, struct vk_sync *frag,
                                    struct vk_sync *sg, struct vk_sync *sf)
{
   CHECK(render != recorded && &sub->job == recorded);
   CHECK(render->view_state.view_index == 0 && recorded->view_state.view_index == 7);
   CHECK(render->ds.addr.addr == 0x3000 && recorded->ds.addr.addr == 0x1000);
   if (fail_render)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   uint64_t geometry = job(PVR_JOB_TYPE_GEOM, deps(geom, 0));
   publish(sg, geometry, 0);
   /* Model a PR followed by optional final FRAG as one ordered stage. */
   publish(sf, job(PVR_JOB_TYPE_FRAG, geometry | deps(frag, 0)), 0);
   return VK_SUCCESS;
}

VkResult pvr_arch_transfer_job_submit(UNUSED struct pvr_transfer_ctx *ctx,
                                      UNUSED struct pvr_sub_cmd_transfer *sub,
                                      struct vk_sync *wait, struct vk_sync *signal)
{
   publish(signal, job(PVR_JOB_TYPE_TRANSFER, deps(wait, 0)), 0);
   return VK_SUCCESS;
}

VkResult pvr_arch_compute_job_submit(struct pvr_compute_ctx *ctx,
                                     UNUSED struct pvr_sub_cmd_compute *sub,
                                     struct vk_sync *wait, struct vk_sync *signal)
{
   CHECK(ctx == &compute || ctx == &query);
   publish(signal, job(ctx == &query ? PVR_JOB_TYPE_QUERY : PVR_JOB_TYPE_COMPUTE,
                       deps(wait, 0)), 0);
   return VK_SUCCESS;
}

void mesa_log(UNUSED enum mesa_log_level level, UNUSED const char *tag,
              UNUSED const char *fmt, ...) {}

bool debug_get_bool_option(UNUSED const char *name, bool fallback)
{
   return fallback;
}
int64_t debug_get_num_option(UNUSED const char *name, int64_t fallback) { return fallback; }
int64_t os_time_get_nano(void) { return 0; }
int64_t os_time_get_absolute_timeout(uint64_t timeout) { return timeout; }

VkResult __vk_errorf(UNUSED const void *obj, VkResult result, UNUSED const char *file,
                     UNUSED int line, UNUSED const char *fmt, ...) { return result; }

VkResult _vk_queue_set_lost(struct vk_queue *q, UNUSED const char *file,
                            UNUSED int line, UNUSED const char *fmt, ...)
{
   q->_lost.lost = 1;
   return VK_ERROR_DEVICE_LOST;
}

VkResult _vk_device_set_lost(UNUSED struct vk_device *device,
                             UNUSED const char *file, UNUSED int line,
                             UNUSED const char *fmt, ...)
{
   return VK_ERROR_DEVICE_LOST;
}

void vk_queue_finish(UNUSED struct vk_queue *queue) {}
void pvr_arch_render_ctx_destroy(UNUSED struct pvr_render_ctx *ctx) {}
void pvr_arch_compute_ctx_destroy(UNUSED struct pvr_compute_ctx *ctx) {}
void pvr_arch_transfer_ctx_destroy(UNUSED struct pvr_transfer_ctx *ctx) {}

static const struct pvr_winsys_ops ops = { .null_job_submit = null_submit };

struct queue_fixture {
   struct pvr_winsys physical_ws, logical_ws;
   struct pvr_physical_device physical;
   struct pvr_device device;
};

static struct pvr_queue
make_queue(struct queue_fixture *f, bool separate_winsys)
{
   f->physical_ws = (struct pvr_winsys){
      .ops = &ops, .features.supports_async_submit_boundary = true,
      .syncobj_type = mock_syncobj_type,
   };
   f->logical_ws = f->physical_ws;
   f->physical_ws.sync_types[0] = &f->physical_ws.syncobj_type;
   f->physical = (struct pvr_physical_device){
      .vk.supported_sync_types = f->physical_ws.sync_types, .ws = &f->physical_ws,
   };
   f->device = (struct pvr_device){
      .vk = { .alloc = *vk_default_allocator(), .physical = &f->physical.vk },
      .pdevice = &f->physical, .queue_count = 1,
      .ws = separate_winsys ? &f->logical_ws : &f->physical_ws,
   };
   return (struct pvr_queue){
      .device = &f->device,
      .compute_ctx = &compute, .query_ctx = &query,
   };
}

static VkResult
submit(struct pvr_queue *q, struct vk_command_buffer **cbs, unsigned count,
       struct vk_sync_wait *wait, struct vk_sync_signal *signal)
{
   return pvr_driver_queue_submit(&q->vk, &(struct vk_queue_submit){
      .command_buffers = cbs, .command_buffer_count = count,
      .waits = wait, .wait_count = !!wait,
      .signals = signal, .signal_count = !!signal,
   });
}

static VkResult idle_queue(struct pvr_queue *q)
{
   return pvr_driver_queue_submit(&q->vk, &(struct vk_queue_submit){ 0 });
}

static void test_binary_multi_wait(void)
{
   CASE("binary multi-wait");
   /* Only the physical winsys's copy of the DRM syncobj type is advertised. */
   struct queue_fixture f;
   struct pvr_queue q = make_queue(&f, true);
   const struct vk_sync_type *type = &f.physical_ws.syncobj_type;
   struct mock_sync sem_in = { .vk.type = type }, sem_out = { .vk.type = type };
   struct pvr_cmd_buffer cb = { 0 };
   struct pvr_sub_cmd cdm = { .type = PVR_SUB_CMD_TYPE_COMPUTE },
                      qry = { .type = PVR_SUB_CMD_TYPE_QUERY };
   struct vk_command_buffer *cbs[] = { &cb.vk };
   struct vk_sync_wait wait = { &sem_in.vk, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0 };
   struct vk_sync_signal signal = { &sem_out.vk, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0 };
   struct vk_sync_wait none_wait = { &sem_out.vk, VK_PIPELINE_STAGE_2_NONE, 0 };
   const uint64_t binary_dep = BITFIELD64_BIT(60);
   const unsigned drains_before = drains;

   list_inithead(&cb.sub_cmds);
   list_addtail(&cdm.link, &cb.sub_cmds);
   list_addtail(&qry.link, &cb.sub_cmds);
   publish(&sem_in.vk, binary_dep, 0);
   CHECK(submit(&q, cbs, 1, &wait, &signal) == VK_SUCCESS && (sem_out.deps & binary_dep));
   CHECK(live == 2 && drains == drains_before);

   /* The next submit drains both private job tails. */
   sem_in.available = false;
   CHECK(submit(&q, NULL, 0, &none_wait, NULL) == VK_SUCCESS);
   CHECK(drains == drains_before + 1 && last_wait_count == 2);
   CHECK(completed & binary_dep);
   CHECK(live == 1 && q.completion_wait_sync);

   CHECK(idle_queue(&q) == VK_SUCCESS);
   CHECK(drains == drains_before + 2 && last_wait_count == 1);
   CHECK(live == 0 && !q.completion_wait_sync);
}

int main(void)
{
   CASE("mixed submit chain");
   struct queue_fixture f;
   struct pvr_queue q = make_queue(&f, false);
   struct pvr_cmd_buffer xcb = { 0 }, gcb = { 0 };
   struct pvr_rt_dataset *rt = NULL;
   struct pvr_render_state render_state = { .layers = 1 };
   struct list_head transfer_cmds, entry;
   struct pvr_sub_cmd xfer = { .type = PVR_SUB_CMD_TYPE_TRANSFER,
                               .transfer.transfer_cmds = &transfer_cmds };
   struct pvr_sub_cmd gfx = { .type = PVR_SUB_CMD_TYPE_GRAPHICS,
                              .gfx = { .rstate = &render_state, .view_mask = 1,
                                 .job = { .run_frag = true, .geometry_terminate = true,
                                    .view_state = { .rt_datasets = &rt, .view_index = 7 },
                                    .ds = { .addr.addr = 0x1000, .layer_size = 0x2000,
                                            .base_array_layer = 1 } } } };
   struct pvr_sub_cmd cdm = { .type = PVR_SUB_CMD_TYPE_COMPUTE },
                      qry = { .type = PVR_SUB_CMD_TYPE_QUERY };
   struct pvr_event host_event = { .state = PVR_EVENT_STATE_SET_BY_HOST };
   struct pvr_event *events[] = { &host_event };
   uint32_t event_stages[] = { PVR_PIPELINE_STAGE_TRANSFER_BIT };
   struct pvr_sub_cmd event_wait = { .type = PVR_SUB_CMD_TYPE_EVENT,
      .event = { .type = PVR_EVENT_TYPE_WAIT,
                 .wait = { .count = 1, .events = events,
                           .wait_at_stage_masks = event_stages } } };
   struct pvr_sub_cmd barrier = { .type = PVR_SUB_CMD_TYPE_EVENT,
      .event = { .type = PVR_EVENT_TYPE_BARRIER,
                 .barrier = { .wait_for_stage_mask = PVR_PIPELINE_STAGE_TRANSFER_BIT,
                              .wait_at_stage_mask = PVR_PIPELINE_STAGE_FRAG_BIT } } };
   struct vk_command_buffer *cbs[] = { &xcb.vk, &gcb.vk };
   struct mock_sync external = { .vk = { &f.physical_ws.syncobj_type, VK_SYNC_IS_TIMELINE } };
   struct mock_sync fence = { .vk.type = &f.physical_ws.syncobj_type };
   struct vk_sync_wait external_wait = { &external.vk, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, 9 };
   struct vk_sync_signal signal = { &fence.vk, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0 };

   list_inithead(&transfer_cmds);
   list_addtail(&entry, &transfer_cmds);
   list_inithead(&xcb.sub_cmds);
   list_inithead(&gcb.sub_cmds);
   list_addtail(&xfer.link, &xcb.sub_cmds);
   list_addtail(&gfx.link, &gcb.sub_cmds);
   gcb.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   recorded = &gfx.gfx.job;

   static const struct {
      unsigned cb;
      bool wait;
      enum pvr_job_type stage;
   } chain[] = {
      { 0, false, PVR_JOB_TYPE_TRANSFER },
      { 1, true,  PVR_JOB_TYPE_GEOM },
      { 0, false, PVR_JOB_TYPE_TRANSFER },
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chain); i++) {
      STEP(i);
      if (chain[i].wait)
         publish(&external.vk, EXTERNAL, 9);
      CHECK(submit(&q, cbs + chain[i].cb, 1, chain[i].wait ? &external_wait : NULL,
                   NULL) == VK_SUCCESS);
      /* Each submit drains the previous frontier, so only an explicit
       * semaphore wait carries a dependency into the next job.
       */
      CHECK(seen[chain[i].stage] == (chain[i].wait ? EXTERNAL : 0));
   }

   CASE("barrier plus multi-tail frontier");
   list_addtail(&barrier.link, &xcb.sub_cmds);
   list_addtail(&cdm.link, &gcb.sub_cmds);
   list_addtail(&qry.link, &gcb.sub_cmds);
   /* The barrier joins this submit's transfer tail into the pending fragment
    * wait; the ALL_COMMANDS signal must then observe every tail and the
    * pending wait in one batch.
    */
   CHECK(submit(&q, cbs, 2, NULL, &signal) == VK_SUCCESS);
   /* Several tails and the pending fragment join went into one signal. */
   CHECK(last_null_wait_count > 1);
   CHECK(fence.deps == (fifo[PVR_JOB_TYPE_TRANSFER] | fifo[PVR_JOB_TYPE_GEOM] |
                        fifo[PVR_JOB_TYPE_FRAG] | fifo[PVR_JOB_TYPE_COMPUTE] |
                        fifo[PVR_JOB_TYPE_QUERY]));
   list_del(&barrier.link);
   CHECK(submit(&q, cbs, 1, NULL, NULL) == VK_SUCCESS);
   CHECK(seen[PVR_JOB_TYPE_TRANSFER] == 0);

   CHECK(idle_queue(&q) == VK_SUCCESS);
   CHECK(live == 0);

   CASE("signal-only wait and timeline reuse");
   uint64_t old_completed = completed;
   external_wait.stage_mask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   publish(&external.vk, BITFIELD64_BIT(62), 9);
   CHECK(submit(&q, NULL, 0, &external_wait, &signal) == VK_SUCCESS);
   CHECK(fence.deps == BITFIELD64_BIT(62) && completed == old_completed);
   publish(&external.vk, 0, 10); /* Public timeline payload can now change. */
   CHECK(submit(&q, cbs + 1, 1, NULL, NULL) == VK_SUCCESS);
   CHECK(seen[PVR_JOB_TYPE_GEOM] == 0);
   CHECK(idle_queue(&q) == VK_SUCCESS);
   CHECK((completed & BITFIELD64_BIT(62)));

   CASE("completion-only wait");
   external_wait.stage_mask = VK_PIPELINE_STAGE_2_NONE;
   external_wait.wait_value = 10;
   publish(&external.vk, BITFIELD64_BIT(61), 10);
   CHECK(submit(&q, NULL, 0, &external_wait, &signal) == VK_SUCCESS);
   CHECK(fence.deps == BITFIELD64_BIT(61) && q.completion_wait_sync);
   fail_drain = true;
   CHECK(idle_queue(&q) == VK_ERROR_DEVICE_LOST);
   fail_drain = false;
   CHECK(idle_queue(&q) == VK_SUCCESS && live == 0);

   CASE("failed wait join");
   fail_null_job = null_jobs + 1;
   CHECK(submit(&q, NULL, 0, &external_wait, &signal) == VK_ERROR_OUT_OF_HOST_MEMORY);
   CHECK(idle_queue(&q) == VK_SUCCESS && live == 0);

   CASE("PR-only render and idle");
   gfx.gfx.job.run_frag = false;
   CHECK(submit(&q, cbs + 1, 1, NULL, NULL) == VK_SUCCESS);
   CHECK(q.last_job_signal_sync[PVR_JOB_TYPE_FRAG]);
   CHECK(idle_queue(&q) == VK_SUCCESS && live == 0);

   CASE("event wait");
   gfx.gfx.job.run_frag = true;
   CHECK(submit(&q, cbs + 1, 1, NULL, NULL) == VK_SUCCESS);
   list_addtail(&event_wait.link, &gcb.sub_cmds);
   CHECK(submit(&q, cbs + 1, 1, NULL, NULL) == VK_SUCCESS);
   list_del(&event_wait.link);
   CHECK(idle_queue(&q) == VK_SUCCESS && live == 0);

   CASE("partial job failure");
   fail_render = true;
   CHECK(submit(&q, cbs, 2, NULL, NULL) == VK_ERROR_DEVICE_LOST);
   CHECK(vk_queue_is_lost(&q.vk));
   CHECK(live == 1 && q.last_job_signal_sync[PVR_JOB_TYPE_TRANSFER]);
   pvr_queue_finish(&q);
   CHECK(live == 0);

   fail_render = false;
   fail_null_job = 0;
   test_binary_multi_wait();
   puts("PVR queue mock: PASS");
   return 0;
}
