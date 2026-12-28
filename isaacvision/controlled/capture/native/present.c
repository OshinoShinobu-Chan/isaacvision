/* Private EGL recording layer for the local Wine runner, x86-64 little endian.
 * The only supported draw path is the indexed client-array path used by the
 * pinned build (0096d500, 00960eb0). Never copy an entire interleaved buffer:
 * only referenced vertex attribute elements belong to a draw.
 */
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

typedef void (*Proc)(void);
static void *egl;
static Proc (*resolve)(const char *);
static void *(*context)(void);
static int (*query)(void *, void *, int, int *);
static int (*swap)(void *, void *);

__attribute__((constructor)) static void init(void) {
    egl = dlopen("libEGL.so.1.1.0", RTLD_NOW | RTLD_LOCAL);
    if (egl) {
        resolve = dlsym(egl, "eglGetProcAddress");
        context = dlsym(egl, "eglGetCurrentContext");
        query = dlsym(egl, "eglQuerySurface");
        swap = dlsym(egl, "eglSwapBuffers");
    }
}

/* Wine also obtains core EGL functions by name on the library handle.
 * Forward them unchanged, including their platform ABI. */
#define FORWARD(f) static Proc find_##f(void) { return egl ? dlsym(egl, #f) : NULL; } \
    void f(void) __attribute__((ifunc("find_" #f)));
FORWARD(eglBindAPI)
FORWARD(eglBindTexImage)
FORWARD(eglChooseConfig)
FORWARD(eglClientWaitSync)
FORWARD(eglCopyBuffers)
FORWARD(eglCreateContext)
FORWARD(eglCreateImage)
FORWARD(eglCreatePbufferFromClientBuffer)
FORWARD(eglCreatePbufferSurface)
FORWARD(eglCreatePixmapSurface)
FORWARD(eglCreatePlatformPixmapSurface)
FORWARD(eglCreatePlatformWindowSurface)
FORWARD(eglCreateSync)
FORWARD(eglCreateWindowSurface)
FORWARD(eglDestroyContext)
FORWARD(eglDestroyImage)
FORWARD(eglDestroySurface)
FORWARD(eglDestroySync)
FORWARD(eglGetConfigAttrib)
FORWARD(eglGetConfigs)
FORWARD(eglGetCurrentContext)
FORWARD(eglGetCurrentDisplay)
FORWARD(eglGetCurrentSurface)
FORWARD(eglGetDisplay)
FORWARD(eglGetError)
FORWARD(eglGetPlatformDisplay)
FORWARD(eglGetSyncAttrib)
FORWARD(eglInitialize)
FORWARD(eglMakeCurrent)
FORWARD(eglQueryAPI)
FORWARD(eglQueryContext)
FORWARD(eglQueryString)
FORWARD(eglQuerySurface)
FORWARD(eglReleaseTexImage)
FORWARD(eglReleaseThread)
FORWARD(eglSurfaceAttrib)
FORWARD(eglSwapInterval)
FORWARD(eglTerminate)
FORWARD(eglWaitClient)
FORWARD(eglWaitGL)
FORWARD(eglWaitNative)
FORWARD(eglWaitSync)

#define GL(f) ((__typeof__(&f))resolve(#f))
#define LIMIT (256u << 20)
#define MAX_NAMES 65536u
#define WIDTH 854
#define HEIGHT 480

static _Thread_local struct {
    FILE *stream;
    char token[65];
    char seeded[65];
    uint32_t scene_seed;
    unsigned seed_phase;
    unsigned char textures[MAX_NAMES], programs[MAX_NAMES];
    unsigned long long seq;
    unsigned size, calls, scans;
    int error, dir;
    void *context, *drawable;
} rec;

static void put(const void *data, size_t size) {
    if (rec.error) return;
    if (size > LIMIT - rec.size || fwrite(data, 1, size, rec.stream) != size)
        rec.error = __LINE__;
    else rec.size += size;
}

static void word(uint32_t u) { put(&u, 4); }
static GLint integer(GLenum p) {
    GLint v = 0;
    GL(glGetIntegerv)(p, &v);
    return v;
}

#define CHECK(cond) do { if (!(cond)) {rec.error = __LINE__; return;} } while (0)

/* The caller has already bound this texture to GL_TEXTURE_2D. */
static void texture(unsigned id, int discard) {
    if (!id) return;
    CHECK(id < MAX_NAMES);
    if (rec.textures[id]) return;
    GLint w = 0, h = 0, fmt = 0;
    GL(glGetTexLevelParameteriv)(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    GL(glGetTexLevelParameteriv)(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);
    GL(glGetTexLevelParameteriv)(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK(w > 0 && h > 0 && w <= 4096 && h <= 4096);
    word('T'); word(id); word(w); word(h); word(fmt);
    GLenum params[] = {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
                       GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T};
    for (int i = 0; i < 4; i++) {
        GLint value = 0;
        GL(glGetTexParameteriv)(GL_TEXTURE_2D, params[i], &value);
        word(value);
    }
    word(!discard);
    if (!discard) {
        CHECK(!integer(GL_PIXEL_PACK_BUFFER_BINDING) && !integer(GL_PACK_ROW_LENGTH)
              && !integer(GL_PACK_SKIP_ROWS) && !integer(GL_PACK_SKIP_PIXELS)
              && integer(GL_PACK_ALIGNMENT) <= 4);
        size_t bytes = (size_t)w * h * 4;
        void *image = calloc(1, bytes);
        CHECK(image);
        GL(glGetTexImage)(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, image);
        put(image, bytes);
        free(image);
    }
    rec.textures[id] = 1;
}

static void program(unsigned id) {
    CHECK(id && id < MAX_NAMES);
    if (rec.programs[id]) return;
    GLuint shaders[3] = {0};
    GLsizei n = 0;
    GL(glGetAttachedShaders)(id, 3, &n, shaders);
    CHECK(n == 2);
    word('P'); word(id);
    for (int i = 0; i < n; i++) {
        GLint len = 0, type = 0;
        GL(glGetShaderiv)(shaders[i], GL_SHADER_TYPE, &type);
        GL(glGetShaderiv)(shaders[i], GL_SHADER_SOURCE_LENGTH, &len);
        CHECK(len > 0 && len <= 262144);
        char *source = malloc(len);
        CHECK(source);
        GL(glGetShaderSource)(shaders[i], len, &len, source);
        word(type); word(len); put(source, len);
        free(source);
    }
    GLint count = 0;
    GL(glGetProgramiv)(id, GL_ACTIVE_ATTRIBUTES, &count);
    CHECK(count >= 1 && count <= 16);
    word(count);
    for (int i = 0; i < count; i++) {
        char name[256] = {0};
        GLint len, size;
        GLenum type;
        GL(glGetActiveAttrib)(id, i, sizeof(name), &len, &size, &type, name);
        CHECK(len > 0 && len < 255 && size == 1);
        word(GL(glGetAttribLocation)(id, name)); word(len); put(name, len);
    }
    rec.programs[id] = 1;
}

static void state(GLbitfield clear) {
    CHECK(++rec.calls <= 16384 && context() == rec.context);
    CHECK(!GL(glIsEnabled)(GL_SCISSOR_TEST) && !GL(glIsEnabled)(GL_STENCIL_TEST));
    GLint target = 0, depth = 0;
    if (integer(GL_DRAW_FRAMEBUFFER_BINDING)) {
        GLint kind = 0;
        GL(glGetFramebufferAttachmentParameteriv)(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &kind);
        CHECK(kind == GL_TEXTURE);
        GL(glGetFramebufferAttachmentParameteriv)(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &target);
        GL(glGetFramebufferAttachmentParameteriv)(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
            GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &depth);
        int prev = integer(GL_TEXTURE_BINDING_2D);
        GL(glBindTexture)(GL_TEXTURE_2D, target);
        texture(target, clear & GL_COLOR_BUFFER_BIT);
        GL(glBindTexture)(GL_TEXTURE_2D, prev);
    }
    GLint vp[4];
    GL(glGetIntegerv)(GL_VIEWPORT, vp);
    word('S'); word(target); word(depth); put(vp, sizeof(vp));
    GLenum settings[] = {GL_BLEND_SRC_RGB, GL_BLEND_DST_RGB, GL_BLEND_SRC_ALPHA,
        GL_BLEND_DST_ALPHA, GL_CULL_FACE_MODE, GL_DEPTH_FUNC, GL_ALPHA_TEST_FUNC};
    for (int i = 0; i < 7; i++) word(integer(settings[i]));
    GLenum flags[] = {GL_BLEND, GL_CULL_FACE, GL_DEPTH_TEST, GL_ALPHA_TEST, GL_DITHER};
    for (int i = 0; i < 5; i++) word(GL(glIsEnabled)(flags[i]));
    if (clear) {
        GLfloat rgba[4] = {0}, z = 0;
        GL(glGetFloatv)(GL_COLOR_CLEAR_VALUE, rgba);
        GL(glGetFloatv)(GL_DEPTH_CLEAR_VALUE, &z);
        word('C'); word(clear); put(rgba, sizeof(rgba)); put(&z, 4);
    }
}

static void draw(GLenum mode, GLsizei count, GLenum type, const void *indices) {
    CHECK(mode == GL_TRIANGLES && type == GL_UNSIGNED_SHORT && count > 0 &&
          count <= 393216 && !(count % 3) && indices && !integer(GL_ELEMENT_ARRAY_BUFFER_BINDING));
    state(0);
    unsigned id = integer(GL_CURRENT_PROGRAM);
    program(id);
    if (rec.error) return;
    GLint n = 0, original = integer(GL_ACTIVE_TEXTURE);
    GL(glGetProgramiv)(id, GL_ACTIVE_UNIFORMS, &n);
    CHECK(n >= 0 && n <= 128);
    for (int i = 0; i < n; i++) {
        char name[256] = {0};
        GLint len, size;
        GLenum kind;
        GL(glGetActiveUniform)(id, i, sizeof(name), &len, &size, &kind, name);
        CHECK(len > 0 && len < 255 && size == 1);
        GLint loc = GL(glGetUniformLocation)(id, name);
        CHECK(loc >= 0);
        uint32_t value[16] = {0};
        if (kind == GL_SAMPLER_2D || kind == GL_INT || kind == GL_BOOL)
            GL(glGetUniformiv)(id, loc, (GLint *)value);
        else GL(glGetUniformfv)(id, loc, (GLfloat *)value);
        if (kind == GL_SAMPLER_2D) {
            CHECK(value[0] < 32);
            GL(glActiveTexture)(GL_TEXTURE0 + value[0]);
            value[1] = integer(GL_TEXTURE_BINDING_2D);
            texture(value[1], 0);
            GL(glActiveTexture)(original);
        }
        word('U'); word(id); word(kind); word(len); put(name, len); put(value, sizeof(value));
    }
    word('D'); word(id); word(count);
    for (GLuint a = 0; a < 16; a++) {
        GLint active = 0, dim = 0, kind = 0, stride = 0, buf = 0, norm = 0;
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &active);
        if (!active) continue;
        void *base = NULL;
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_SIZE, &dim);
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_TYPE, &kind);
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &stride);
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &buf);
        GL(glGetVertexAttribiv)(a, GL_VERTEX_ATTRIB_ARRAY_NORMALIZED, &norm);
        GL(glGetVertexAttribPointerv)(a, GL_VERTEX_ATTRIB_ARRAY_POINTER, &base);
        CHECK(!buf && base && dim >= 1 && dim <= 4 &&
              (kind == GL_FLOAT || kind == GL_UNSIGNED_BYTE));
        unsigned bytes = dim * (kind == GL_FLOAT ? 4 : 1);
        if (!stride) stride = bytes;
        CHECK(stride >= (int)bytes && stride <= 4096);
        word(a); word(dim); word(kind); word(norm);
        for (int i = 0; i < count && !rec.error; i++) {
            unsigned index = ((const uint16_t *)indices)[i];
            put((unsigned char *)base + index * stride, bytes);
        }
    }
    word(UINT32_MAX);
}

static void record_draw(GLenum mode, GLsizei n, GLenum kind, const void *indices) {
    if (rec.stream && !rec.error && n) draw(mode, n, kind, indices);
    GL(glDrawElements)(mode, n, kind, indices);
}

static void record_clear(GLbitfield mask) {
    if (rec.stream && !rec.error && mask) state(mask);
    GL(glClear)(mask);
}

/* v1.7.9b.J835, FUN_0090b240 / 006c3d50 / 006c3d90. The game normally
 * initializes this generator from the clock. Reinitialize only the private
 * copy's game RNG, on its own render thread at fixed update boundaries.
 * The controller checks the copied EXE digest before starting Wine. Require
 * the corresponding image mappings too; do not assume a fixed image base. */
static int seed_game(uint32_t seed) {
    const char *path = getenv("IV_GAME_EXE");
    struct stat image;
    if (!path || lstat(path, &image) || !S_ISREG(image.st_mode) ||
        image.st_uid != geteuid() || image.st_nlink != 1) return 0;
    FILE *maps = fopen("/proc/self/maps", "re");
    if (!maps) return 0;
    char line[8192], access[5];
    unsigned long base = 0, start, end, offset, inode;
    unsigned maj, min;
    int index_ok = 0, state_ok = 0;
    while (fgets(line, sizeof(line), maps)) {
        if (sscanf(line, "%lx-%lx %4s %lx %x:%x %lu", &start, &end, access,
                   &offset, &maj, &min, &inode) != 7) continue;
        int own = inode == image.st_ino && makedev(maj, min) == image.st_dev;
        if (own && !offset && !strcmp(access, "r--p") && end-start == 0x1000)
            base = start;
        if (!base || strcmp(access, "rw-p")) continue;
        if (own && start == base + 0x7a9000 && offset == 0x7a8000 &&
            end >= base + 0x7c5308) index_ok = 1;
        if (start <= base + 0x7ffe10 && end >= base + 0x8007d0 &&
            start >= base + 0x7a9000 && end <= base + 0x80b000 &&
            (own || !inode)) state_ok = 1;
    }
    fclose(maps);
    if (!index_ok || !state_ok || base > UINT32_MAX - 0x85f000) return 0;
    uint32_t *index = (uint32_t *)(base + 0x7c5304);
    uint32_t *state = (uint32_t *)(base + 0x7ffe10);
    if (*index > 624) return 0;
    state[0] = seed;
    for (unsigned i = 1; i < 624; ++i) {
        uint32_t last = state[i-1];
        state[i] = UINT32_C(1812433253) * (last ^ (last >> 30)) + i;
    }
    *index = 624;
    return 1;
}

/* The game's render callback owns the private mod-data mailbox until
 * the next render. Read the observation inside the actual presenting thread,
 * not from a log interval. A and B must occupy consecutive swaps. */
static int marker(char *token, char **body, size_t *length) {
    const char *path = getenv("IV_GL_MAILBOX");
    if (!path) return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 66 || st.st_size > 1048576) {
        close(fd);
        return 0;
    }
    char data[67] = {0};
    int ok = read(fd, data, 66) == 66 && data[1] == ' ' &&
             strspn(data + 2, "0123456789abcdef") == 64;
    int result = 0;
    if (ok && data[0] == 'S' && st.st_size >= 68 && st.st_size <= 77 &&
        !rec.stream && strcmp(rec.seeded, data + 2)) {
        char number[12] = {0};
        if (read(fd, number, st.st_size-66) == st.st_size-66 && number[0] == ' ' &&
            strspn(number+1, "0123456789") == (size_t)st.st_size-67) {
            unsigned long seed = strtoul(number+1, NULL, 10);
            if (seed && seed <= INT32_MAX && seed_game(seed)) {
                memcpy(rec.seeded, data+2, 65);
                rec.scene_seed = (uint32_t)seed;
                rec.seed_phase = 1;
                rec.scans = 0;
            }
        }
    }
    int same_job = ok && !strcmp(rec.seeded, data+2);
    if (same_job && !rec.stream && st.st_size == 66 &&
        ((data[0] == 'G' && rec.seed_phase == 1) || (data[0] == 'H' && rec.seed_phase == 2))) {
        if (seed_game(rec.scene_seed + rec.seed_phase)) rec.seed_phase++;
        else rec.seed_phase = 0;
    }
    int ready = same_job && rec.seed_phase == 3;
    if (ready && data[0] == 'A' && st.st_size == 66)
        result = 1;
    if (ready && st.st_size > 67 && ((data[0] == 'B' && rec.stream) ||
        (data[0] == 'W' && !rec.stream && rec.scans < 124))) {
        char c;
        *length = st.st_size - 67;
        *body = malloc(*length);
        if (*body && read(fd, &c, 1) == 1 && c == '\n' &&
            read(fd, *body, *length) == (ssize_t)*length) result = data[0] == 'B' ? 2 : 3;
    }
    close(fd);
    memcpy(token, data + 2, 64);
    token[64] = 0;
    return result;
}

static void finish(void *display, void *window, const char *token, int scan) {
    int w = 0, h = 0;
    query(display, window, 0x3057, &w); /* EGL_WIDTH */
    query(display, window, 0x3056, &h); /* EGL_HEIGHT */
    if (window != rec.drawable || context() != rec.context ||
        w != WIDTH || h != HEIGHT || (!scan && !rec.calls) || !token || strcmp(token, rec.token) ||
        integer(GL_READ_FRAMEBUFFER_BINDING) || integer(GL_READ_BUFFER) != GL_BACK ||
        integer(GL_PIXEL_PACK_BUFFER_BINDING) || integer(GL_PACK_ROW_LENGTH) ||
        integer(GL_PACK_SKIP_ROWS) || integer(GL_PACK_SKIP_PIXELS) ||
        integer(GL_PACK_ALIGNMENT) > 4) { if (!rec.error) rec.error = __LINE__; }
    if (!rec.error) {
        size_t bytes = WIDTH * HEIGHT * 4;
        void *pixels = calloc(1, bytes);
        if (!pixels) rec.error = __LINE__;
        else {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            uint64_t ns = now.tv_sec * UINT64_C(1000000000) + now.tv_nsec;
            GL(glReadPixels)(0, 0, WIDTH, HEIGHT, GL_BGRA, GL_UNSIGNED_BYTE, pixels);
            word('F'); put(&ns, 8); put(pixels, bytes); free(pixels);
        }
    }
}

static void publish(int ok, const char *token, int scan) {
    if (!ok) rec.error = __LINE__;
    if (fclose(rec.stream)) rec.error = __LINE__;
    rec.stream = NULL;
    if (!rec.error) {
        char file[80];
        if (scan) snprintf(file, sizeof(file), "%s-%03u", rec.token, rec.scans++);
        if (linkat(rec.dir, "pending", rec.dir, scan ? file : rec.token, 0)) rec.error = __LINE__;
    }
    if (rec.error) {
        int fd = openat(rec.dir, "failure", O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW, 0600);
        if (fd >= 0) {
            dprintf(fd, "capture line=%d calls=%u token=%d\n",
                    rec.error, rec.calls, token && !strcmp(token, rec.token));
            close(fd);
        }
    }
    unlinkat(rec.dir, "pending", 0);
    close(rec.dir);
}

static void arm(const char *path, const char *token, void *window, int scan) {
    rec.dir = open(path, O_DIRECTORY|O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
    if (rec.dir < 0) return;
    int fd = openat(rec.dir, "pending", O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC, 0600);
    if (fd < 0) { close(rec.dir); return; }
    rec.stream = fdopen(fd, "wb");
    if (!rec.stream) {
        close(fd); unlinkat(rec.dir, "pending", 0); close(rec.dir); return;
    }
    rec.context = context();
    rec.drawable = window;
    rec.error = rec.size = rec.calls = 0;
    memset(rec.textures, 0, sizeof(rec.textures));
    memset(rec.programs, 0, sizeof(rec.programs));
    memcpy(rec.token, token, sizeof(rec.token));
    put(scan ? "IVW1" : "IVG1", 4); put(token, 64);
    uint64_t next = rec.seq + (scan ? 0 : 1);
    put(&next, 8);
}

int eglSwapBuffers(void *display, void *window) {
    const char *path = getenv("IV_GL_DIR");
    char token[65] = {0};
    char *body = NULL;
    size_t length = 0;
    rec.seq++;
    int event = path ? marker(token, &body, &length) : 0;
    /* Scouting saves pixels and observation only. An IVW1 file cannot be
     * replayed or promoted; selected phases require a new full IVG1 capture. */
    if (event == 3) arm(path, token, window, 1);
    if (rec.stream) {
        if (event == 2 || event == 3) { put(body, length); word(length); }
        finish(display, window, event >= 2 ? token : NULL, event == 3);
    }
    free(body);
    int ok = swap(display, window);
    if (rec.stream) publish(ok, token, event == 3);
    if (ok && event == 1) arm(path, token, window, 0);
    return ok;
}

Proc eglGetProcAddress(const char *name) {
    if (!resolve || !context || !query || !swap) return NULL;
    if (!strcmp(name, "eglSwapBuffers")) return (Proc)eglSwapBuffers;
    if (!strcmp(name, "glDrawElements")) return (Proc)record_draw;
    if (!strcmp(name, "glClear")) return (Proc)record_clear;
    return resolve(name);
}
