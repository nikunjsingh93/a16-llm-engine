// What sharing memory with a graphics chip costs: mem <GB> <pieces>. Once with memory of the driver's, once with the program's own (imported):
// the time of an empty job while that much is shared, and how fast the processor reads it (in order, and 64 bytes at random places).
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <immintrin.h>
#include <vulkan/vulkan.h>
#define CK(x) do { VkResult e_ = (x); if (e_) { printf("%s: error %d (line %d)\n", #x, e_, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int c, char **v) {
  size_t all = (size_t)(atof(v[1]) * 1e9), pcs = atoi(v[2]), sz = (all / pcs) >> 21 << 21;
  VkApplicationInfo ai = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3}; VkInstanceCreateInfo ii = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai}; VkInstance in; CK(vkCreateInstance(&ii, 0, &in));
  unsigned np = 8; VkPhysicalDevice ps[8], pd = 0; vkEnumeratePhysicalDevices(in, &np, ps); VkPhysicalDeviceProperties pr;
  for (unsigned i = 0; i < np; i++) { vkGetPhysicalDeviceProperties(ps[i], &pr); if (pr.vendorID == 0x1002) { pd = ps[i]; break; } }
  printf("%s, driver %u.%u.%u, %u allocations at most\n", pr.deviceName, VK_VERSION_MAJOR(pr.driverVersion), VK_VERSION_MINOR(pr.driverVersion), VK_VERSION_PATCH(pr.driverVersion), pr.limits.maxMemoryAllocationCount);
  VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(pd, &m);
  for (int i = 0; i < (int)m.memoryTypeCount; i++) printf("  type %d: heap %d (%.1f GB) flags %x\n", i, m.memoryTypes[i].heapIndex, m.memoryHeaps[m.memoryTypes[i].heapIndex].size * 1e-9, m.memoryTypes[i].propertyFlags);
  unsigned nq = 8, q = 0; VkQueueFamilyProperties qp[8]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp); for (unsigned i = 0; i < nq; i++) if ((qp[i].queueFlags & 2) && !(qp[i].queueFlags & 1)) q = i;
  float pri = 1; VkDeviceQueueCreateInfo qi = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = q, .queueCount = 1, .pQueuePriorities = &pri};
  VkPhysicalDeviceVulkan12Features f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .bufferDeviceAddress = 1}; const char *ext[] = {"VK_EXT_external_memory_host"};
  VkDeviceCreateInfo di = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .enabledExtensionCount = 1, .ppEnabledExtensionNames = ext}; VkDevice d; CK(vkCreateDevice(pd, &di, 0, &d)); VkQueue Q; vkGetDeviceQueue(d, q, 0, &Q);
  VkCommandPoolCreateInfo cp = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = q}; VkCommandPool CP; CK(vkCreateCommandPool(d, &cp, 0, &CP)); VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = CP, .commandBufferCount = 1}; VkCommandBuffer cb; CK(vkAllocateCommandBuffers(d, &ca, &cb));
  VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence F; CK(vkCreateFence(d, &fi, 0, &F));
  VkDeviceMemory mem[4096]; VkBuffer buf[4096]; char *p[4096];
  volatile unsigned *flag = 0; VkBuffer fb;
  for (int own = 0; own < 2; own++) {
    double t = now();
    for (size_t i = 0; i < pcs + (own ? 0 : 1); i++) {
      size_t z = i == pcs ? 4096 : sz;
      VkExternalMemoryBufferCreateInfo eb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT};
      VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = own ? &eb : 0, .size = z, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT}; VkBuffer b; CK(vkCreateBuffer(d, &bi, 0, &b));
      VkMemoryRequirements r; vkGetBufferMemoryRequirements(d, b, &r); int ty = -1; unsigned bits = r.memoryTypeBits;
      void *h = 0; if (own) { char *a = mmap(0, z + (2 << 20), 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); a = (char *)(((size_t)a + (2 << 20) - 1) >> 21 << 21); madvise(a, z, MADV_HUGEPAGE); memset(a, 1, z); h = a; }
      for (int k = 0; k < (int)m.memoryTypeCount; k++) { int f = m.memoryTypes[k].propertyFlags; if (bits >> k & 1 && (f & 2) && (f & 4) && (f & 8)) { ty = k; break; } }
      VkImportMemoryHostPointerInfoEXT im = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, .pHostPointer = h};
      VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = own ? &im : 0, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
      VkMemoryAllocateInfo a = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &af, .allocationSize = own ? z : r.size, .memoryTypeIndex = ty}; VkDeviceMemory mm; CK(vkAllocateMemory(d, &a, 0, &mm)); CK(vkBindBufferMemory(d, b, mm, 0));
      if (!own) { CK(vkMapMemory(d, mm, 0, VK_WHOLE_SIZE, 0, &h)); memset(h, 1, z); }
      if (i == pcs) { flag = h; fb = b; } else mem[i] = mm, buf[i] = b, p[i] = h;
    }
    printf("%s memory: %.1f GB in %zu pieces made in %.2f s\n", own ? "the program's" : "the driver's", pcs * sz * 1e-9, pcs, now() - t);
    double sub = 0, seen = 0, done = 0; int N = 200;
    for (int i = 1; i <= N; i++) {
      VkCommandBufferBeginInfo be = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = 1}; vkResetCommandPool(d, CP, 0); vkBeginCommandBuffer(cb, &be); vkCmdFillBuffer(cb, fb, 0, 64, i);
      VkMemoryBarrier br = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT}; vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &br, 0, 0, 0, 0); vkEndCommandBuffer(cb);
      VkSubmitInfo su = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb}; double a = now(); CK(vkQueueSubmit(Q, 1, &su, F)); double b = now(); while (*flag != (unsigned)i) _mm_pause(); double e = now(); CK(vkWaitForFences(d, 1, &F, 1, ~0ull)); done += now() - a; sub += b - a; seen += e - a; vkResetFences(d, 1, &F); }
    printf("  an empty job: handed over in %.0f us, its mark seen after %.0f, its fence after %.0f\n", sub / N * 1e6, seen / N * 1e6, done / N * 1e6);
    __m256i s = _mm256_setzero_si256(); t = now(); for (size_t i = 0; i < pcs; i++) for (size_t k = 0; k < sz; k += 64) s = _mm256_add_epi8(s, _mm256_add_epi8(_mm256_load_si256((void *)(p[i] + k)), _mm256_load_si256((void *)(p[i] + k + 32)))); double a = now() - t;
    unsigned x = 1; size_t n = 20000000; t = now(); for (size_t i = 0; i < n; i++) { x = x * 1664525 + 1013904223 + (_mm256_extract_epi32(s, 0) & 1); size_t o = (((unsigned long long)x << 20) ^ x * 77ull) % (pcs * sz); s = _mm256_add_epi8(s, _mm256_load_si256((void *)(p[o / sz] + o % sz / 64 * 64))); } double b = now() - t;
    printf("  one thread reads it at %.1f GB/s; a random line in %.1f ns (%d)\n", pcs * sz / a * 1e-9, b / n * 1e9, _mm256_extract_epi32(s, 1) & 1);
    for (size_t i = 0; i < pcs; i++) { vkDestroyBuffer(d, buf[i], 0); vkFreeMemory(d, mem[i], 0); }
  }
  fflush(stdout); _Exit(0);
}
