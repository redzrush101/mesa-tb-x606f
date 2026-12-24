/*
 * Copyright © 2026 Yassin Rezai
 * SPDX-License-Identifier: MIT
 *
 * Standalone tablet probe (not a Meson/host test): see shared-buffer-sync.md.
 * VGEM supplies a real reservation fence independently of the PVR scheduler.
 */
#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <gbm.h>
#include <linux/dma-buf.h>
#include <xf86drm.h>
#include <drm_fourcc.h>

/* vgem_drm.h is not shipped by all libdrm packages. */
struct vgem_attach { uint32_t handle, flags, out_fence, pad; };
struct vgem_signal { uint32_t fence, flags; };
#define VGEM_ATTACH DRM_IOWR(DRM_COMMAND_BASE + 1, struct vgem_attach)
#define VGEM_SIGNAL DRM_IOW(DRM_COMMAND_BASE + 2, struct vgem_signal)
#define VGEM_WRITE 1
#define SIDE 32
#define DELAY_MS 1000

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%d: %s failed (errno=%d)\n", __LINE__, #x, errno); \
   exit(2); \
} } while (0)

struct buffer {
   struct gbm_bo *bo;
   uint32_t vgem_handle, pitch;
   size_t size;
   int fd;
   uint8_t *map;
   GLuint tex;
};

static void
cpu_sync(const struct buffer *bo, uint64_t flags)
{
   struct dma_buf_sync sync = { .flags = flags | DMA_BUF_SYNC_WRITE };
   if (flags == DMA_BUF_SYNC_END)
      atomic_thread_fence(memory_order_seq_cst);
   CHECK(drmIoctl(bo->fd, DMA_BUF_IOCTL_SYNC, &sync) == 0);
}

static void
fill(const struct buffer *bo, uint8_t r, uint8_t g, uint8_t b)
{
   for (unsigned y = 0; y < SIDE; y++) {
      uint8_t *row = bo->map + y * bo->pitch;
      for (unsigned x = 0; x < SIDE; x++)
         memcpy(row + 4 * x, (uint8_t[]){r, g, b, 255}, 4);
   }
}

static struct buffer
make_buffer(struct gbm_device *alloc, int vgem, EGLDisplay dpy, unsigned unit)
{
   struct buffer bo = {
      .bo = gbm_bo_create(alloc, SIDE, SIDE, GBM_FORMAT_ABGR8888,
                          GBM_BO_USE_LINEAR | GBM_BO_USE_RENDERING),
   };
   CHECK(bo.bo);
   bo.pitch = gbm_bo_get_stride(bo.bo);
   bo.size = bo.pitch * SIDE;
   bo.fd = gbm_bo_get_fd(bo.bo);
   CHECK(bo.fd >= 0 && drmPrimeFDToHandle(vgem, bo.fd, &bo.vgem_handle) == 0);
   bo.map = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, bo.fd, 0);
   CHECK(bo.map != MAP_FAILED);
   cpu_sync(&bo, DMA_BUF_SYNC_START);
   fill(&bo, 255, unit ? 255 : 0, unit ? 255 : 0);
   cpu_sync(&bo, DMA_BUF_SYNC_END);

   const EGLint attr[] = {
      EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_ABGR8888,
      EGL_DMA_BUF_PLANE0_FD_EXT, bo.fd, EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
      EGL_DMA_BUF_PLANE0_PITCH_EXT, bo.pitch, EGL_NONE,
   };
   PFNEGLCREATEIMAGEKHRPROC create = (void *)eglGetProcAddress("eglCreateImageKHR");
   PFNEGLDESTROYIMAGEKHRPROC destroy = (void *)eglGetProcAddress("eglDestroyImageKHR");
   PFNGLEGLIMAGETARGETTEXTURE2DOESPROC bind = (void *)eglGetProcAddress("glEGLImageTargetTexture2DOES");
   CHECK(create && destroy && bind);
   EGLImageKHR image = create(dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, NULL, attr);
   CHECK(image != EGL_NO_IMAGE_KHR);
   glGenTextures(1, &bo.tex);
   glActiveTexture(GL_TEXTURE0 + unit);
   glBindTexture(GL_TEXTURE_2D, bo.tex);
   bind(GL_TEXTURE_2D, image);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
   glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
   CHECK(destroy(dpy, image) && glGetError() == GL_NO_ERROR);
   return bo;
}

static GLuint
compile(GLenum type, const char *src)
{
   GLuint shader = glCreateShader(type);
   glShaderSource(shader, 1, &src, NULL);
   glCompileShader(shader);
   GLint ok;
   glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
   CHECK(ok);
   return shader;
}

static void
init_draw(void)
{
   static const float points[] = { -1, -1, 3, -1, -1, 3 };
   GLuint prog = glCreateProgram();
   glAttachShader(prog, compile(GL_VERTEX_SHADER,
                                "attribute vec2 p; void main(){gl_Position=vec4(p,0.,1.);}"));
   glAttachShader(prog, compile(GL_FRAGMENT_SHADER,
                                "precision mediump float; uniform sampler2D a,b;"
                                "void main(){gl_FragColor=texture2D(a,vec2(.5))*texture2D(b,vec2(.5));}"));
   glBindAttribLocation(prog, 0, "p");
   glLinkProgram(prog);
   GLint ok;
   glGetProgramiv(prog, GL_LINK_STATUS, &ok);
   CHECK(ok);
   glUseProgram(prog);
   glUniform1i(glGetUniformLocation(prog, "a"), 0);
   glUniform1i(glGetUniformLocation(prog, "b"), 1);
   glEnableVertexAttribArray(0);
   glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, points);
}

static int64_t
now_ms(void)
{
   struct timespec t;
   CHECK(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
   return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

struct gate {
   int vgem;
   struct vgem_signal signal;
   const struct buffer *fill;
};

static void *
release(void *opaque)
{
   struct gate *g = opaque;
   struct timespec delay = { .tv_sec = DELAY_MS / 1000,
                             .tv_nsec = (DELAY_MS % 1000) * 1000000 };
   while (nanosleep(&delay, &delay))
      CHECK(errno == EINTR);
   if (g->fill) {
      fill(g->fill, 0, 255, 0);
      cpu_sync(g->fill, DMA_BUF_SYNC_END);
   }
   CHECK(drmIoctl(g->vgem, VGEM_SIGNAL, &g->signal) == 0);
   return NULL;
}

static bool
busy(int fd, short events)
{
   struct pollfd p = { .fd = fd, .events = events };
   int ret = poll(&p, 1, 0);
   CHECK(ret == 0 || (ret == 1 && p.revents == events));
   return ret == 0;
}

int
main(int argc, char **argv)
{
   if (argc != 4 || (strcmp(argv[3], "read") && strcmp(argv[3], "write"))) {
      fprintf(stderr, "usage: %s PVR_RENDER_NODE VGEM_RENDER_NODE read|write\n", argv[0]);
      return 2;
   }
   bool write = !strcmp(argv[3], "write");
   int pvr = open(argv[1], O_RDWR | O_CLOEXEC), vgem = open(argv[2], O_RDWR | O_CLOEXEC);
   CHECK(pvr >= 0 && vgem >= 0);
   drmVersionPtr version = drmGetVersion(vgem);
   CHECK(version && !strcmp(version->name, "vgem"));
   drmFreeVersion(version);

   struct gbm_device *gbm = gbm_create_device(pvr);
   CHECK(gbm);
   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
   CHECK(dpy != EGL_NO_DISPLAY && eglInitialize(dpy, NULL, NULL));
   CHECK(eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint cfg_attr[] = {
      EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT, EGL_NONE,
   };
   const EGLint ctx_attr[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
   EGLConfig cfg;
   EGLint n;
   CHECK(eglChooseConfig(dpy, cfg_attr, &cfg, 1, &n) && n == 1);
   EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
   CHECK(ctx != EGL_NO_CONTEXT && eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
   const char *renderer = (const char *)glGetString(GL_RENDERER);
   CHECK(renderer && (strstr(renderer, "powervr") || strstr(renderer, "PowerVR") ||
                      strstr(renderer, "GE8320")));
   printf("renderer: %s\n", renderer);

   /* A separate open file keeps the driver's import independent of the owner. */
   int alloc_fd = open(argv[1], O_RDWR | O_CLOEXEC);
   CHECK(alloc_fd >= 0);
   struct gbm_device *alloc = gbm_create_device(alloc_fd);
   CHECK(alloc);
   struct buffer src = make_buffer(alloc, vgem, dpy, 0);
   struct buffer tracked = make_buffer(alloc, vgem, dpy, 1);
   GLuint fbo, out;
   glGenTextures(1, &out);
   glActiveTexture(GL_TEXTURE2);
   glBindTexture(GL_TEXTURE_2D, out);
   glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, SIDE, SIDE, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
   glGenFramebuffers(1, &fbo);
   glBindFramebuffer(GL_FRAMEBUFFER, fbo);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   glViewport(0, 0, SIDE, SIDE);
   init_draw();
   glDrawArrays(GL_TRIANGLES, 0, 3);
   uint8_t px[4];
   glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
   CHECK(glGetError() == GL_NO_ERROR && px[0] == 255 && !px[1] && !px[2]);

   if (write) {
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src.tex, 0);
      CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   } else {
      /* Start before attaching the synthetic writer, otherwise START would
       * wait on our own fence. The worker ends the epoch before signaling.
       */
      cpu_sync(&src, DMA_BUF_SYNC_START);
   }
   struct vgem_attach attach = { .handle = src.vgem_handle, .flags = write ? 0 : VGEM_WRITE };
   CHECK(drmIoctl(vgem, VGEM_ATTACH, &attach) == 0);
   CHECK(busy(src.fd, POLLOUT) && busy(src.fd, POLLIN) == !write);
   struct gate gate = { .vgem = vgem, .signal.fence = attach.out_fence,
                        .fill = write ? NULL : &src };
   pthread_t worker;
   int64_t start = now_ms();
   CHECK(pthread_create(&worker, NULL, release, &gate) == 0);
   if (write) {
      glClearColor(0, 0, 1, 1);
      glClear(GL_COLOR_BUFFER_BIT);
   } else {
      glDrawArrays(GL_TRIANGLES, 0, 3);
   }
   glFlush();
   int64_t flush = now_ms() - start;
   bool published_read = !write && busy(tracked.fd, POLLOUT);
   if (write)
      glFinish();
   else
      glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
   int64_t complete = now_ms() - start;
   CHECK(pthread_join(worker, NULL) == 0 && glGetError() == GL_NO_ERROR);
   if (write) {
      glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      CHECK(glGetError() == GL_NO_ERROR);
   }
   printf("glFlush=%lld ms, completion=%lld ms, pixel=%u/%u/%u",
          (long long)flush, (long long)complete, px[0], px[1], px[2]);
   if (!write)
      printf(", outbound READ fence=%s", published_read ? "pending" : "missing");
   puts("");
   bool ok = flush < DELAY_MS / 2 && complete >= DELAY_MS - 25 && !px[0] &&
             (write ? !px[1] && px[2] == 255 : px[1] == 255 && !px[2] && published_read);
   eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
   eglDestroyContext(dpy, ctx);
   eglTerminate(dpy);
   gbm_device_destroy(gbm);
   munmap(src.map, src.size);
   munmap(tracked.map, tracked.size);
   close(src.fd);
   close(tracked.fd);
   gbm_bo_destroy(src.bo);
   gbm_bo_destroy(tracked.bo);
   gbm_device_destroy(alloc);
   close(alloc_fd);
   close(vgem);
   close(pvr);
   return !ok;
}
