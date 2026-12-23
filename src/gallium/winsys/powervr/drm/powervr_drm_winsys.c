/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 */

#include "c11/threads.h"
#include "util/os_file.h"
#include "util/u_screen.h"
#include "renderonly/renderonly.h"

#include "powervr/powervr_public.h"

#include "powervr_drm_public.h"

/* u_pipe_screen_lookup_or_create() only invokes the creation callback on a
 * cache miss. The renderonly is consumed by that callback, so remember
 * whether it ran and release the caller's copy when the lookup hit an
 * existing screen or creation failed.
 */
static thread_local struct renderonly *powervr_created_ro;

static struct pipe_screen *
powervr_drm_create_screen(int fd, const struct pipe_screen_config *config,
                          struct renderonly *ro)
{
   struct pipe_screen *screen;
   int dup_fd;

   dup_fd = os_dupfd_cloexec(fd);
   if (dup_fd < 0)
      return NULL;

   screen = powervr_screen_create(dup_fd, config, ro);
   if (screen)
      powervr_created_ro = ro;

   return screen;
}

static struct pipe_screen *
powervr_drm_lookup_or_create(int fd, const struct pipe_screen_config *config,
                             struct renderonly *ro)
{
   struct pipe_screen *screen;

   powervr_created_ro = NULL;
   screen = u_pipe_screen_lookup_or_create(fd, config, ro,
                                           powervr_drm_create_screen);
   if (ro && powervr_created_ro != ro)
      ro->destroy(ro);

   return screen;
}

struct pipe_screen *
powervr_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   return powervr_drm_lookup_or_create(fd, config, NULL);
}

struct pipe_screen *
powervr_drm_screen_create_renderonly(int fd, struct renderonly *ro,
                                     const struct pipe_screen_config *config)
{
   return powervr_drm_lookup_or_create(fd, config, ro);
}
